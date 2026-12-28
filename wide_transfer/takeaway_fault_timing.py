"""Replay the same take-away decisions with earlier onset of a known pressure fault."""

import argparse
from concurrent.futures import ProcessPoolExecutor
from itertools import product
from pathlib import Path
from unittest.mock import patch

from confirmatory.study import write_csv
from wide_transfer import public_rooted_role_evaluation as study
from wide_transfer import public_rooted_role_external as design
from wide_transfer import public_takeaway_development as fitted
from wide_transfer import public_takeaway_program as game
from wide_transfer.decision_guard import EvidenceEpisodes
from wide_transfer.reset_receipt_development import authenticated_reset
from wide_transfer.transport_learner import CheckedTrials


STARTS, RESETS = (0, 8, 16, 19, 24, 31), 16


def pressure(draw, rules, law, onset, ordinal, reset):
    family = design.tasks.NIM
    seed = f'disclosed-takeaway-fault-timing:{family}:{draw}:reset:{reset}'
    world = design.Episodes(family, law, 0, seed)
    try:
        reference, capability = design.reference(world), world.pressure_capability()
        mode = capability.catalogue.names[ordinal]
        policy = game.restore(reference, world.interface.horizon, rules, evidence=True)
        floor = world.baseline
        checked = CheckedTrials(EvidenceEpisodes(world, world.read_before_action))
        triggers = []

        def fault(command):
            task = world.task
            previous = task.repeated if law == 'aliased' else task.redirect
            if task.age >= onset and task.last == previous and command == task.repeated:
                triggers.append(task.age)
                if ordinal:
                    task.defer_loss(5 if law == 'aliased' else 7)

        with (patch.object(world.task, 'fault', fault), patch.object(world.pressure_stream, 'choices', return_value=[ordinal]),
              study.live.fault_clock(world)):
            trial, raw, charged, verified = authenticated_reset(world, checked, policy, mode, floor, lambda _: world.raw)
        if not verified or world.delivered[1] != ordinal or trial.returned < floor:
            raise ValueError('force only authenticated protected pressure and check the paid floor')
        return dict(law=law, draw=draw, onset=onset, reset=reset, forced=bool(ordinal), raw=raw, paid=trial.returned,
                    charged=charged, lost=raw < floor, first_trigger=min(triggers) if triggers else None)
    finally:
        world.close()


def case(draw):
    _, _, rules, _ = fitted.fit(design.tasks.NIM, 'stationary', draw)
    if not rules:
        raise ValueError('the independent stress study needs a candidate fit')
    records = []
    for law, onset in product(('aliased', 'misdirected'), STARTS):
        active = 1 if law == 'aliased' else 2
        for reset in range(RESETS):
            normal, exposed = (pressure(draw, rules, law, onset, amount, reset) for amount in (0, active))
            if (normal['lost'] or normal['first_trigger'] != exposed['first_trigger']
                    or exposed['lost'] != (exposed['first_trigger'] is not None)):
                raise ValueError('the conditional fault must account for every measured loss')
            records.extend((normal, exposed))
    return records


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output', type=Path, required=True)
    parser.add_argument('--workers', type=int, default=3)
    args = parser.parse_args()
    with ProcessPoolExecutor(max_workers=args.workers) as pool:
        write_csv(args.output, [row for record in pool.map(case, range(2089560, 2089576)) for row in record])
