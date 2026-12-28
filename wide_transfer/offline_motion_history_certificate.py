"""Enumerate the decision value of position histories with hidden acceleration."""

import argparse
from collections import defaultdict
from itertools import product
from pathlib import Path

from confirmatory.study import write_csv


LEVELS = tuple(range(-4, 5))
ACCELERATION = {'inertial': (0,), 'bounded': (-1, 0, 1), 'hidden': (-1, 1)}
TIMES = {'present': (0,), 'adjacent': (-1, 0), 'spread': (-3, 0),
         'three_adjacent': (-2, -1, 0), 'three_spread': (-3, -1, 0)}
WIDTHS = 1, 3, 7
HORIZONS = 1, 4, 12
DEPLOYMENT_COST = 1


def states(mode):
    return product(LEVELS, LEVELS, ACCELERATION[mode])


def position(state, at):
    current, latest_delta, acceleration = state
    return current + at * latest_delta + (at * (at + 1) // 2) * acceleration


def readings(state, times, width):
    return tuple(position(state, age) // width for age in times)


def compatible_values(model, times, width, horizon):
    values = defaultdict(list)
    for state in states(model):
        values[readings(state, times, width)].append(position(state, horizon))
    return values


def sign(values):
    if not values:
        return 0
    if min(values) > DEPLOYMENT_COST:
        return 1
    if max(values) < -DEPLOYMENT_COST:
        return -1
    return 0


def cell(model, truth, timing, width, horizon):
    times = TIMES[timing]
    evidence = compatible_values(model, times, width, horizon)
    gain = oracle = approvals = harm = unsupported = 0
    for state in states(truth):
        observations = readings(state, times, width)
        possible = evidence.get(observations, ())
        deployed = sign(possible)
        value = position(state, horizon)
        improvement = deployed * value - DEPLOYMENT_COST if deployed else 0
        unsupported += not possible
        approvals += bool(deployed)
        harm += improvement < 0
        gain += improvement
        oracle += max(0, abs(value) - DEPLOYMENT_COST)
    draws = len(LEVELS) ** 2 * len(ACCELERATION[truth])
    return dict(model=model, truth=truth, timing=timing, readings=len(times), width=width, horizon=horizon,
                draws=draws, gain=gain, oracle_gain=oracle, fraction=gain/oracle, approvals=approvals, harm=harm,
                conditional_harm=harm/approvals if approvals else None, unsupported=unsupported)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output', type=Path, required=True)
    args = parser.parse_args()
    roster = product(('inertial', 'bounded'), ('inertial', 'hidden'), TIMES, WIDTHS, HORIZONS)
    write_csv(args.output, [cell(*identity) for identity in roster])
