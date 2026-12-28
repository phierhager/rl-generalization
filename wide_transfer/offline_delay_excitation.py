"""Compute exact safe-release ceilings for two indistinguishable actuator delays."""

import argparse
from itertools import product
from math import sqrt
from pathlib import Path
from statistics import NormalDist

from confirmatory.study import write_csv


INITIAL = 1.
DECAY = (.50, .97, 1.)
HORIZONS = (8, 32, 128)
DRIVE, NOISE = .20, .35
RISK_LEVEL = .05
NORMAL = NormalDist()


def actions(horizon):
    yield 'constant', (INITIAL,) * horizon
    yield 'middle_switch', (INITIAL,) * (horizon // 2) + (-INITIAL,) * (horizon // 2)
    yield 'last_switch', (INITIAL,) * (horizon - 1) + (-INITIAL,)
    yield 'alternating', tuple((-1.) ** (tick + 1) for tick in range(horizon))


def separation(decay, commands):
    shifted = (INITIAL, *commands[:-1])
    differences = tuple(DRIVE * (now - before) for now, before in zip(commands, shifted, strict=True))
    innovation_distance = sqrt(sum(delta**2 for delta in differences)) / NOISE
    weights = tuple(decay**step for step in reversed(range(len(commands))))
    terminal_distance = abs(sum(weight * delta for weight, delta in zip(weights, differences, strict=True)))
    terminal_distance /= NOISE * sqrt(sum(weight**2 for weight in weights))
    return innovation_distance, terminal_distance


def operating_point(distance):
    threshold = NORMAL.inv_cdf(1. - RISK_LEVEL)
    return NORMAL.cdf(distance - threshold), 2. * NORMAL.cdf(distance / 2.) - 1.


def rows():
    for decay, horizon in product(DECAY, HORIZONS):
        for experiment, commands in actions(horizon):
            switches = sum(now != prev for now, prev in zip(commands, (INITIAL, *commands[:-1]), strict=True))
            complete, last = separation(decay, commands)
            for observation, distance in (('path', complete), ('last_state', last)):
                release, variation = operating_point(distance)
                yield dict(decay=decay, horizon=horizon, experiment=experiment, observation=observation,
                           switches=switches, distance=distance, total_variation=variation,
                           favorable_release=release, adverse_release=RISK_LEVEL, normalized_gain=.95 * release)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output', type=Path, required=True)
    args = parser.parse_args()
    write_csv(args.output, list(rows()))
