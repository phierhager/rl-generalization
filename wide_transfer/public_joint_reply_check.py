"""Reproduce the disclosed public reply discovery and latent readout checks."""

import argparse
from concurrent.futures import ProcessPoolExecutor
from functools import partial
from pathlib import Path
from unittest.mock import patch

import numpy as np

from confirmatory.study import write_csv
from wide_transfer import clock_context_motion_external as design
from wide_transfer import public_joint_reply_development as probe


REPEATS, LIMIT = 12, 20000
CODING = design.tasks.CODING
CONTROL = (design.tasks.NATIVE, design.tasks.RADIATIVE, design.tasks.COLORING)


def assess(world, reference, capability, frame, model, mode, seed):
    """The assessor alone sees the realized latent word and requested component."""
    commands = tuple(sorted(set(capability.allowed_commands) - {reference.fallback}))
    trials = probe.evidence.Trials(world, capability, LIMIT, world.baseline, lambda _: world.raw)
    read = probe.decoder(model)
    actor = probe.DeadlineController(probe.TimedProbe(reference, commands, seed, frame))
    count, correct, valid_episodes = 0, 0, 0
    for _ in range(REPEATS):
        outcome = trials.sample(actor, 'independent_reply_verification')
        if outcome is None:
            break
        trace, _ = outcome
        words, _ = probe.path(trace)
        readouts = probe.read_frame(np.asarray([words]), frame)
        task = world.task
        order = task.permutations[mode == 'dynamics']
        if readouts is None or readouts.shape[1] != len(task.words):
            continue
        valid_episodes += 1
        for actual, word in zip(task.words, readouts[0], strict=True):
            expected = tuple(task.coded(task.MASK + actual[column] if mode == 'observation'
                                        else task.REPORT + 3 * address + actual[column], mode, True)
                             for address, column in enumerate(order))
            count += 1
            correct += read(word) == expected
    return dict(test_episodes=valid_episodes, test_words=count, correct_words=correct,
                test_charge=world.spent, test_clean=trials.clean)


def case(identity, *, aggregate=True):
    family, law, draw = identity
    seed = f'disclosed-joint-reply:{family}:{draw}'
    fit = design.Episodes(family, law, 0, f'{seed}:fit')
    try:
        with patch.object(fit, 'discovery_scope', True):
            frame, model, proof = probe.fit(fit, design.reference(fit), fit.pressure_capability(), seed, LIMIT,
                                            aggregate=aggregate)
    finally:
        fit.close()
    row = dict(family=family, law=law, draw=draw, **proof)
    if frame:
        row.update(period=frame.period, replies=len(frame.replies), request=frame.request,
                   query_command=frame.replies[0].command)
    if model and family == CODING:
        world = design.Episodes(family, law, 0, f'{seed}:assessment')
        try:
            with patch.object(world, 'discovery_scope', True):
                row.update(assess(world, design.reference(world), world.pressure_capability(), frame, model, world.regime, seed))
        finally:
            world.close()
    return row


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output', required=True, type=Path)
    parser.add_argument('--first-draw', required=True, type=int)
    parser.add_argument('--draws', default=32, type=int)
    parser.add_argument('--single-time-threshold', action='store_true')
    args = parser.parse_args()
    laws = [(CODING, law) for law in design.regimes(CODING)]
    laws.extend((family, design.NOMINATIONS[family]) for family in CONTROL)
    roster = [(family, law, draw) for family, law in laws
              for draw in range(args.first_draw, args.first_draw + args.draws)]
    with ProcessPoolExecutor(max_workers=5) as workers:
        evaluate = partial(case, aggregate=not args.single_time_threshold)
        write_csv(args.output, list(workers.map(evaluate, roster)))
