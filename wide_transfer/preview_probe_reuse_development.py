"""Test whether the trajectories that locate a decision boundary also teach actions."""

import argparse
from concurrent.futures import ProcessPoolExecutor
from itertools import product
from pathlib import Path
from unittest.mock import patch

from confirmatory.study import write_csv
from wide_transfer import preview_boundary_development as boundary


replay, design, trajectory, protected = boundary.replay, boundary.design, boundary.trajectory, boundary.protected
ENROLL = replay.enroll


def case(identity):
    family, law, draw = identity
    seed = f'disclosed-preview-probe-reuse:{family}:{draw}'
    world = design.Episodes(family, law, 0, f'{seed}:boundary')
    scout = []
    try:
        cap, reference = world.pressure_capability(), design.reference(world)
        trials = trajectory.evidence.Trials(world, cap, protected.FIT_BUDGET, world.baseline, lambda _: world.raw)
        base = trials.gather

        def capture(actor, count, stage):
            records = base(actor, count, stage)
            if stage == 'preview_unstructured':
                scout.extend(records)
            return records

        with patch.object(world, 'discovery_scope', True), patch.object(trials, 'gather', capture):
            start, report = boundary.discover(trials, reference, cap, seed)
        spent = world.spent
        if spent != sum(receipt[2] for receipt in trials.receipts):
            raise ValueError('every reused exploratory trajectory must already be charged')
        if not trials.clean or start is None:
            scout.clear()
    finally:
        world.close()
    result = []
    for arm in ('boundary_only', 'reuse_scout'):
        reused = scout if arm == 'reuse_scout' else []

        def enroll(samples, phase, floor, canonical):
            return ENROLL([*samples, *reused], phase, floor, canonical)

        with patch.object(replay, 'enroll', enroll):
            score = boundary.evaluate(family, law, seed, start, spent)
        result.append(dict(family=family, law=law, draw=draw, arm=arm, boundary=start, search_cost=spent,
                           reused_episodes=len(reused), **report, **score))
    return result


if __name__ == '__main__':
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument('--output', type=Path, required=True)
    cli.add_argument('--first-draw', type=int, required=True)
    cli.add_argument('--draws', type=int, default=8)
    args = cli.parse_args()
    tasks = product(replay.FAMILIES, ('stationary', 'objective', 'observation', 'actions'),
                    range(args.first_draw,args.first_draw+args.draws))
    with ProcessPoolExecutor(max_workers=4) as pool:
        write_csv(args.output, [row for group in pool.map(case,tasks) for row in group])
