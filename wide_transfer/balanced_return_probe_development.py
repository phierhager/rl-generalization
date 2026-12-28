"""Test balanced action contrasts for faster repair of a known observation partition."""

import argparse
from concurrent.futures import ProcessPoolExecutor
from itertools import product
from pathlib import Path
from random import Random
from unittest.mock import patch

import numpy as np

from confirmatory.study import write_csv
from wide_transfer import return_occupancy_development as return_maps
from wide_transfer import verify_return_map_transfer as disclosed


WIDTH, RESETS = 3, 16
BEACON = disclosed.disclosed.disclosed.BEACON
WAVE, KLONDIKE = disclosed.WAVE, disclosed.NATIVE
FAMILIES = WAVE, KLONDIKE, BEACON
ARMS = 'independent_tables', 'balanced_tables', 'single_context_changes'


def multiply(left, right):
    product = (left if right & 1 else 0) ^ ((left << 1) if right & 2 else 0)
    return product ^ 7 if product & 4 else product


def tables(arm, commands, incumbent, random):
    if len(commands) != 4:
        raise ValueError('the frozen balanced design needs four legal task commands')
    if arm == 'independent_tables':
        return [tuple(random.choice(commands) for _ in range(WIDTH)) for _ in range(RESETS)]
    if arm == 'balanced_tables':
        labels, values = list(range(4)), list(commands)
        random.shuffle(labels)
        random.shuffle(values)
        pool = [tuple(values[multiply(rate, labels[index]) ^ start] for index in range(WIDTH))
                for rate, start in product(range(4), repeat=2)]
        random.shuffle(pool)
        return pool
    changes = [tuple(command if point == index else incumbent for point in range(WIDTH))
               for index, command in product(range(WIDTH), commands) if command != incumbent]
    random.shuffle(changes)
    pool = [*changes, *changes[:RESETS-len(changes)]]
    random.shuffle(pool)
    return pool


def assessed(design, family, law, seed, table):
    world = design.Episodes(family, law, 0, f'{seed}:assessment')
    try:
        capability, reference = world.pressure_capability(), design.reference(world)
        limit = return_maps.ASSESS * (world.interface.horizon + 1)
        trials = return_maps.evidence.Trials(world, capability, limit, world.baseline, lambda _: world.raw)
        value = return_maps.response(trials, reference, table, return_maps.ASSESS, 'paired_constant_and_map_assessment')
        if value is None:
            raise ValueError('the independent pure-law assessment must complete')
        return (value-world.baseline) / (design.ceiling(family, law)-world.baseline)
    finally:
        world.close()


def compare(identity):
    family, law, draw = identity
    design = disclosed.panel(family)
    seed = f'disclosed-balanced-return-contrasts:{family}:{draw}'
    rows = []
    for arm in ARMS:
        world = design.Episodes(family, law, 0, seed)
        try:
            cap, reference = world.pressure_capability(), design.reference(world)
            commands = tuple(command for command in cap.allowed_commands if command != reference.fallback)
            trials = return_maps.evidence.Trials(world, cap, (2*len(commands)+RESETS)*(world.interface.horizon+1),
                                                world.baseline, lambda _: world.raw)
            with patch.object(world, 'discovery_scope', True):
                baseline_values = [return_maps.response(trials, reference, (command,), 2, 'constant_screen')
                                   for command in commands]
                if any(value is None for value in baseline_values):
                    raise ValueError('the constant selection requires complete protected evidence')
                best = commands[max(range(len(commands)), key=baseline_values.__getitem__)]
                assignments = tables(arm, commands, best, Random(f'{seed}:assignments'))
                observations = [trials.sample(return_maps.actor(table, reference), 'structured_return_contrast')
                                for table in assignments]
                if any(item is None for item in observations):
                    raise ValueError('the matched map acquisition needs all protected resets')
            paths = [return_maps.evidence.words_and_commands(rollout, include_terminal=True) for rollout, _ in observations]
            x = np.asarray([return_maps.features(path, commands, WIDTH) for path in paths])
            y = np.asarray([raw-world.baseline for _, raw in observations])
            _, spread, _, weights = return_maps.fit(x, y)
            learned = tuple(commands[index] for index in (weights/spread).reshape(WIDTH, -1).argmax(axis=1))
            support = (x-x.mean(axis=0)).reshape(len(x), WIDTH, len(commands))
            residual = support-support.mean(axis=-1, keepdims=True)
            singular = np.linalg.svd(residual.reshape(len(x), -1), compute_uv=False)
            minimum = singular[WIDTH*(len(commands)-1)-1]
            constant = assessed(design, family, law, seed, (best,))
            score = assessed(design, family, law, seed, learned)
            rows.append(dict(family=family, law=law, draw=draw, arm=arm, gain=score, constant_gain=constant,
                             lift=score-constant, context_partition=WIDTH, min_contrast_singular=minimum,
                             learned_table=str(learned), interactions=world.spent))
        finally:
            world.close()
    return rows


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--first-draw', type=int, required=True)
    parser.add_argument('--draws', type=int, default=8)
    parser.add_argument('--output', type=Path, required=True)
    args = parser.parse_args()
    cases = product(FAMILIES, return_maps.ORDINARY, range(args.first_draw, args.first_draw+args.draws))
    with ProcessPoolExecutor(max_workers=4) as pool:
        write_csv(args.output, [row for group in pool.map(compare, cases) for row in group])
