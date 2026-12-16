"""Use terminal probes to identify or reject a sparse capture objective."""

import argparse
from itertools import product
from pathlib import Path

import numpy as np

from confirmatory.study import write_csv
from wide_transfer import motion_selection_development as selection
from wide_transfer import piecewise_motion_development as motion


GOALS = np.array((-.54, -.31, .31, .54))
OUTSIDE = 0.
GAP_CENTERS = (GOALS[:-1] + GOALS[1:]) / 2.
POSITION_MARGIN, SPEED_LIMIT = .082, .093
CONTROLS, LENGTH, ROUNDS = 128, 8, 12
ARMS = ('uniform', 'all_goals', 'compatible_goals')
DRAWS = range(2099640, 2099648)


def fits(family, edited, draw):
    seed = f'disclosed-goal-query:{family}:{edited}:{draw}'
    source = motion.generate(family, edited, masked=False, burst=1, count=64, seed=f'{seed}:fit')
    review = motion.generate(family, edited, masked=False, burst=2, count=32, seed=f'{seed}:select')
    return selection.choose_models(source, review)[1]


def native(family, edited, initial, plan, winds):
    transition = motion.MODELS[family][0]
    current = initial
    for action, wind in zip(plan, winds, strict=True):
        current = transition(*current, motion.COMMANDS[action], edited, wind)
    return current


def capture_labels(positions, speeds, goals):
    return (np.abs(positions[:, None] - goals) <= POSITION_MARGIN) & (np.abs(speeds[:, None]) <= SPEED_LIMIT)


def probe(initial, controls, model, arm, live, tick):
    if arm == 'uniform' or not live.any():
        return controls[0]
    projections = selection.rollout(initial, controls, model)
    if arm == 'compatible_and_null' and tick % 3 == 2:
        unclaimed = GAP_CENTERS[((tick - 2) // 3) % len(GAP_CENTERS)]
        null_error = np.abs(projections[:, 0] - unclaimed) / POSITION_MARGIN
        null_error += np.abs(projections[:, 1]) / SPEED_LIMIT
        return controls[null_error.argmin()]
    support = np.ones(len(GOALS), dtype=bool) if arm == 'all_goals' else live
    values = capture_labels(projections[:, 0], projections[:, 1], GOALS)
    choices = values[:, support].sum(axis=1)
    count = support.sum()
    split = choices * (count - choices)
    # A positive outcome is still useful when one proposed goal remains.
    if count == 1:
        split = choices
    mismatch = np.abs(projections[:, 0, None] - GOALS) / POSITION_MARGIN
    mismatch += np.abs(projections[:, 1, None]) / SPEED_LIMIT
    order = np.lexsort((np.min(mismatch[:, support], axis=1), -split))
    return controls[order[0]]


def candidate_stream(family, edited, draw, context):
    family_id = tuple(motion.MODELS).index(family)
    rng = np.random.default_rng(np.random.SeedSequence((84161, family_id, int(edited), draw, context)))
    _, position, speed, noise = motion.MODELS[family]
    for _ in range(ROUNDS):
        initial = rng.uniform(-position, position), rng.uniform(-speed, speed)
        controls = rng.integers(len(motion.COMMANDS), size=(CONTROLS, LENGTH))
        winds = rng.uniform(-noise, noise, size=LENGTH)
        yield initial, controls, winds


def assess(family, edited, draw, target, masked, arm, model, context, *, falsification=False):
    live = np.ones(len(GOALS), dtype=bool)
    identified, rejected = None, None
    positive, wrong = 0, False
    for tick, (initial, controls, winds) in enumerate(candidate_stream(family, edited, draw, context), 1):
        plan = probe(initial, controls, model, arm, live, tick)
        final_position, final_speed = native(family, edited, initial, plan, winds)
        observed = abs(final_position - target) <= POSITION_MARGIN and abs(final_speed) <= SPEED_LIMIT
        positive += observed
        spatial = np.abs(final_position - GOALS) <= POSITION_MARGIN
        actual = spatial & (abs(final_speed) <= SPEED_LIMIT)
        # In the masked law, a failed near-target attempt can still have had excessive speed.
        if masked:
            live &= spatial if observed else np.ones(len(GOALS), dtype=bool)
        else:
            live &= actual == observed
        if not live.any():
            rejected = tick
            identified, wrong = None, False
            break
        if live.sum() == 1 and observed and identified is None and positive >= (2 if falsification else 1):
            identified = tick
            wrong = GOALS[live][0] != target
            if not falsification:
                break
    return dict(family=family, edited=edited, draw=draw, context=context, target=target, outside=target not in GOALS,
                masked=masked, arm=arm, identified=identified, rejected=rejected, wrong=wrong, successes=positive,
                continuing_goals=int(live.sum()))


def study(falsification=False):
    draws = range(2099680, 2099688) if falsification else DRAWS
    targets = (*GOALS, *GAP_CENTERS) if falsification else (*GOALS, OUTSIDE)
    arms = ('compatible_goals', 'compatible_and_null') if falsification else ARMS
    for family, edited, draw in product(motion.MODELS, (False, True), draws):
        model = fits(family, edited, draw)
        for context, target in enumerate(targets):
            for masked, arm in product((False, True), arms):
                yield assess(family, edited, draw, target, masked, arm, model, context, falsification=falsification)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output', type=Path, required=True)
    parser.add_argument('--falsification', action='store_true')
    args = parser.parse_args()
    write_csv(args.output, list(study(args.falsification)))
