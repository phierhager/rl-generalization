"""Test whether fresh complete-return probes benefit from neighboring archived programs."""

import argparse
from concurrent.futures import ProcessPoolExecutor
from itertools import product
from pathlib import Path
from random import Random
from statistics import mean
from unittest.mock import patch

from confirmatory.study import write_csv
from wide_transfer import completed_window_transfer_external as completed
from wide_transfer import variable_length_program_development as events
from wide_transfer.envelope_learner import DeadlineController


UNIFORM, LOCAL = ARMS = 'uniform_fresh_programs', 'archive_neighborhood_programs'
FIT, PRIOR_FIT, ASSESS = 48, 80, 32
PANELS = {**events.PANELS, **dict.fromkeys(completed.NOMINATIONS, completed)}
FAMILIES = (events.cutting_panel.tasks.CUTTING, events.cutting_panel.tasks.CAPSTAN, events.cutting_panel.tasks.NATIVE,
            completed.tasks.NATIVE, completed.tasks.STEERING)
LAWS = 'stationary', 'objective', 'dynamics', 'actions'
slot = events.slot


def setup(trials, world, reference):
    paths, commands = events.reference_scope(trials, world, reference)
    counts = tuple(events.complete_count(path) for path in paths)
    return (max(counts) if counts and min(counts) > 0 and len(commands) == 3 else 0), commands


def stationary(design, family, seed):
    world = design.Episodes(family, 'stationary', 0, seed)
    try:
        with patch.object(world, 'discovery_scope', True):
            ref = design.reference(world)
            trials = slot.trials(world, events.PASSIVE + PRIOR_FIT)
            maximum, commands = setup(trials, world, ref)
            bank, count = (events.variable_programs(trials, ref, maximum, commands, seed, PRIOR_FIT)
                           if maximum else ({}, 0))
            return bank, maximum, commands, count
    finally:
        world.close()


def perturb(base, commands, edit_size, rng):
    positions = set(rng.sample(range(len(base)), min(edit_size, len(base))))
    return tuple(rng.choice(tuple(choice for choice in commands if choice != action)) if index in positions else action
                 for index, action in enumerate(base))


def proposals(trials, reference, commands, maximum, old, seed):
    base, local = Random(f'{seed}:uniform'), Random(f'{seed}:local')
    fresh = []
    for index in range(FIT):
        default = tuple(base.choice(commands) for _ in range(maximum))
        use_prior = old and index % 3 != 0
        anchors = {**old, **slot.fit(fresh, commands, slot.REPLAY)} if use_prior else {}
        candidates = {word: perturb(tape, commands, 1 + index % 2, local) for word, tape in sorted(anchors.items())}
        actor = events.VariableEvents(reference, maximum, default, candidates)
        result = trials.sample(DeadlineController(actor), 'archive_seeded_complete_program' if candidates else 'uniform_complete_program')
        if result is None:
            break
        trial, value = result
        words, _ = slot.evidence.words_and_commands(trial)
        count = events.complete_count(words)
        applied = tuple(command for _, command, _ in trial.trace if command in commands)
        expected = actor.start(trial.observation)[4]
        if 0 < count <= maximum and applied == expected[:count]:
            fresh.append((trial.observation[0], applied, value - trials.floor))
    return slot.fit(fresh, commands, slot.REPLAY), len(fresh)


def train(design, family, law, seed, previous, arm):
    world = design.Episodes(family, law, 0, seed)
    try:
        with patch.object(world, 'discovery_scope', True):
            ref = design.reference(world)
            trials = slot.trials(world, events.PASSIVE + FIT)
            maximum, commands = setup(trials, world, ref)
            bank, prior_maximum, prior_commands, _ = previous
            compatible = maximum and maximum <= prior_maximum and commands == prior_commands
            old = bank if arm == LOCAL and compatible else {}
            candidate, count = proposals(trials, ref, commands, maximum, old, seed) if maximum else ({}, 0)
        return candidate, maximum, count, world.spent, not trials.clean
    finally:
        world.close()


def assess(design, family, law, seed, bank, maximum):
    world = design.Episodes(family, law, 0, seed)
    try:
        with patch.object(world, 'discovery_scope', True):
            trials = slot.trials(world, ASSESS)
            policy = DeadlineController(events.VariableEvents(design.reference(world), maximum, None, bank))
            data = trials.gather(policy, ASSESS, 'independent_program_transfer_score')
        width = design.ceiling(family, law) - world.baseline
        return (mean((score - world.baseline) / width for _, score in data) if len(data) == ASSESS else 0.,
                not trials.clean)
    finally:
        world.close()


def case(identity):
    family, draw = identity
    design = PANELS[family]
    seed = f'disclosed-local-complete-programs:{family}:{draw}'
    archive = stationary(design, family, f'{seed}:stationary')
    for law in LAWS:
        prior_gain, prior_loss = assess(design, family, law, f'{seed}:score', *archive[:2])
        for arm in ARMS:
            candidate, maximum, count, spent, train_loss = train(design, family, law, f'{seed}:new-law', archive, arm)
            gain, loss = assess(design, family, law, f'{seed}:score', candidate, maximum)
            yield dict(family=family, draw=draw, law=law, arm=arm, prior_gain=prior_gain, gain=gain,
                       fit_charge=spent, complete=count, prior_complete=archive[-1], contexts=len(candidate),
                       scope_failure=prior_loss or train_loss or loss)


def compare(identity):
    return list(case(identity))


if __name__ == '__main__':
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument('--first-draw', type=int, required=True)
    cli.add_argument('--draws', type=int, default=12)
    cli.add_argument('--output', type=Path, required=True)
    args = cli.parse_args()
    cases = product(FAMILIES, range(args.first_draw, args.first_draw + args.draws))
    with ProcessPoolExecutor(max_workers=4) as pool:
        write_csv(args.output, [row for rows in pool.map(compare, cases) for row in rows])
