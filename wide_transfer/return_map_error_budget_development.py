"""Stress whether direction-specific error budgets predict extrapolated map quality."""

import argparse
from concurrent.futures import ProcessPoolExecutor
from itertools import product
from pathlib import Path
from random import Random
from unittest.mock import patch

import numpy as np

from confirmatory.study import write_csv
from wide_transfer import return_occupancy_development as maps


def contrast(x, commands, table, incumbent):
    visits = x.mean(axis=0).reshape(len(table), len(commands)).sum(axis=1)
    direction = np.zeros((len(table), len(commands)))
    for index, command in enumerate(table):
        direction[index, commands.index(command)] += visits[index]
        direction[index, commands.index(incumbent)] -= visits[index]
    return direction.ravel()


def error_budget(x, y, direction, indices):
    training, training_values = x[indices], y[indices]
    center, spread, intercept, weights = maps.fit(training, training_values)
    design = (training-center) / spread
    residual = (design @ weights + intercept) - training_values
    support = design.T @ design + maps.RIDGE * np.eye(design.shape[1])
    projected = direction / spread
    radius = np.sqrt(max(0., projected @ np.linalg.solve(support, projected)))
    error = float(radius * np.sqrt(np.mean(residual ** 2)))
    return float(projected @ weights), error


def evaluate(identity):
    family, law, draw, repeats = identity
    seed = f'disclosed-terminal-occupancy-error-budget:{family}:{draw}'
    world = maps.disclosed.Episodes(family, law, 0, seed)
    try:
        capability, reference = world.pressure_capability(), maps.disclosed.reference(world)
        commands = tuple(command for command in capability.allowed_commands if command != reference.fallback)
        widths = list(maps.WIDTHS) * repeats
        count = len(widths) + len(commands) * maps.CHECK
        trials = maps.evidence.Trials(world, capability, count * (world.interface.horizon + 1), world.baseline,
                                      lambda _: world.raw)
        random = Random(f'{seed}:sealed-randomized-map')
        random.shuffle(widths)
        with patch.object(world, 'discovery_scope', True):
            bank = [tuple(random.choice(commands) for _ in range(width)) for width in widths]
            records = [trials.sample(maps.actor(table, reference), 'randomized_terminal_evidence') for table in bank]
            if any(record is None for record in records):
                raise ValueError('the protected random map stream did not complete')
            constants = [maps.response(trials, reference, (command,), maps.CHECK, 'constant_comparator')
                         for command in commands]
        if any(value is None for value in constants):
            raise ValueError('the comparator selection needs its complete independent resets')
        incumbent = commands[max(range(len(commands)), key=constants.__getitem__)]
        table, width, ratio = maps.nominate(records, commands, trials.floor)
        if not table:
            return dict(family=family, law=law, draw=draw, resets=count, projection=width, error_ratio=ratio,
                        evaluated=False, changes=False, predicted_margin=None, directional_error=None,
                        directional_lower=None, revised_lower=None, paired_gain=None, point_gain=None)
        paths = [maps.evidence.words_and_commands(episode, include_terminal=True) for episode, _ in records]
        x = np.asarray([maps.features(path, commands, width) for path in paths])
        y = np.asarray([raw-trials.floor for _, raw in records])
        direction = contrast(x, commands, table, incumbent)
        margin, error = error_budget(x, y, direction, slice(None))
        halves = [error_budget(x, y, direction, slice(index, None, 2)) for index in range(2)]
        conservative = min(point - 1.645 * uncertainty for point, uncertainty in halves)
        reference_value, _ = maps.assess(family, law, seed, (incumbent,))
        map_value, _ = maps.assess(family, law, seed, table)
        payout = maps.disclosed.ceiling(family, law) - trials.floor
        return dict(family=family, law=law, draw=draw, resets=count, projection=width, error_ratio=ratio,
                    evaluated=True, changes=any(command != incumbent for command in table),
                    predicted_margin=margin/payout, directional_error=error/payout,
                    directional_lower=(margin-1.645*error)/payout, revised_lower=conservative/payout,
                    paired_gain=(map_value-reference_value)/payout, point_gain=(map_value-trials.floor)/payout)
    finally:
        world.close()


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--first-draw', type=int, required=True)
    parser.add_argument('--draws', type=int, default=12)
    parser.add_argument('--output', type=Path, required=True)
    args = parser.parse_args()
    cohort = product(maps.disclosed.NOMINATIONS, maps.ORDINARY,
                     range(args.first_draw, args.first_draw + args.draws), (4, 8))
    with ProcessPoolExecutor(max_workers=4) as pool:
        write_csv(args.output, list(pool.map(evaluate, cohort)))
