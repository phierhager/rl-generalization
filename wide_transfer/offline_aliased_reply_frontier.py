"""Compute safe decision frontiers when delayed replies omit their producer."""

import argparse
from collections import defaultdict
from fractions import Fraction
from functools import cache
from itertools import product
from math import gcd
from pathlib import Path

from confirmatory.study import write_csv


IDLE, MISSING, ANONYMOUS = -1, -1, 2
HORIZONS, WINDOWS = (3, 5, 7), (1, 2, 4)
CHANNELS = {'immediate': (2, 8, 0), 'delayed': (2, 4, 4)}
SETTINGS = {'named': (False, False), 'anonymous': (True, False), 'isolated': (True, True)}


def normalized(weights):
    divisor = gcd(*weights.values())
    return tuple(sorted((state, count // divisor) for state, count in weights.items()))


def branches(belief, action, width, weights, masked):
    clipped = width + 1
    total = sum(weights)
    consequences = defaultdict(lambda: defaultdict(int))
    deliveries = ((0, total),) if action == IDLE else tuple(enumerate(weights))
    for (pending, age0, age1), count in belief:
        for latency, probability in deliveries:
            if not probability:
                continue
            arrived = action if latency == 1 and pending == MISSING else pending
            future = action if latency == 2 else MISSING
            ages = min(clipped, age0 + 1), min(clipped, age1 + 1)
            updated = (0, ages[1]) if arrived == 0 else (ages[0], 0) if arrived == 1 else ages
            symbol = ANONYMOUS if masked and arrived != MISSING else arrived
            consequences[symbol][future, *updated] += count * probability
    denominator = total * sum(count for _, count in belief)
    return tuple((Fraction(sum(conditional.values()), denominator), normalized(conditional))
                 for conditional in consequences.values())


def certified(belief, width):
    return all(age1 < age0 <= width for (_, age0, age1), _ in belief)


def frontier(width, weights, *, masked, isolated):
    @cache
    def best(belief, budget):
        if certified(belief, width):
            return Fraction(1)
        if not budget:
            return Fraction(0)
        must_wait = isolated and any(state[0] != MISSING for state, _ in belief)
        allowed = (IDLE,) if must_wait else (IDLE, 0, 1)
        return max(sum(probability * best(next_belief, budget - 1)
                       for probability, next_belief in branches(belief, action, width, weights, masked))
                   for action in allowed)

    initial = (((MISSING, width + 1, width + 1), 1),)
    return tuple(best(initial, budget) for budget in HORIZONS)


def table():
    for (law, weights), width, (feedback, modes) in product(CHANNELS.items(), WINDOWS, SETTINGS.items()):
        masked, isolated = modes
        for budget, probability in zip(HORIZONS, frontier(width, weights, masked=masked, isolated=isolated), strict=True):
            yield dict(law=law, window=width, feedback=feedback, probes=budget,
                       certified_fraction=float(probability), numerator=probability.numerator,
                       denominator=probability.denominator)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output', type=Path, required=True)
    args = parser.parse_args()
    write_csv(args.output, list(table()))
