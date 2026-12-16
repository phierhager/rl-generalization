"""Compute the best robust decisions when public closures hide the removal order."""

import argparse
from collections import Counter
from fractions import Fraction
from functools import cache
from itertools import product
from math import ceil
from pathlib import Path

from confirmatory.study import write_csv


TYPES = range(3)
FRAME_DISAGREEMENTS = {0: Fraction(2, 9), 2: Fraction(2, 3), 3: Fraction(1, 9)}


def disagreement_counts(frames):
    accumulated = Counter({0: Fraction(1)})
    for _ in range(frames):
        following = Counter()
        for total, probability in accumulated.items():
            for difference, weight in FRAME_DISAGREEMENTS.items():
                following[total + difference] += probability * weight
        accumulated = following
    return accumulated


def robust_value(frames, required):
    horizon = 3 * frames

    @cache
    def value(remaining, oldest, newest):
        if not remaining:
            return Fraction(oldest * (oldest >= required) + newest * (newest >= required), 2 * horizon)

        def finish(first, second, count, different):
            return max(value(remaining - 1, first + count - different + choice, second + count - choice)
                       for choice in range(different+1))

        # The first close reveals whether the third opening has arrived.
        all_openings = sum(finish(oldest, newest, 3, 2 * (x != z)) for x, z in product(TYPES, repeat=2)) / 9
        interleaved = Fraction(0)
        for x, y in product(TYPES, repeat=2):
            assignments = ((1, 1),) if x == y else ((1, 0), (0, 1))
            interleaved += max(sum(finish(oldest + first, newest + second, 2, (y != z) + (z != x))
                                   for z in TYPES) for first, second in assignments)
        return (all_openings + interleaved / 27) / 2

    return value(frames, 0, 0)


def calculate(frames):
    horizon = frames * 3
    required = ceil(Fraction(4, 5) * horizon)
    mistakes = horizon - required
    counts = disagreement_counts(frames)
    wrong_order = sum(probability * Fraction(horizon - different, horizon) for different, probability in counts.items()
                      if different <= mistakes)
    either_order = (1 + wrong_order) / 2
    oracle_lookahead = sum(probability * (Fraction(2 * horizon - different, 2 * horizon)
                                         if different <= 2 * mistakes else Fraction(1, 2))
                           for different, probability in counts.items())
    online = robust_value(frames, required)
    if not either_order <= online <= oracle_lookahead or sum(counts.values()) != 1:
        raise ValueError('the robust optimum must lie between feasible randomization and full lookahead')
    return dict(frames=frames, commitments=horizon, required=required,
                both_can_pass=float(sum(probability for different, probability in counts.items() if different <= 2 * mistakes)),
                random_order_gain=float(either_order), exact_online_gain=str(online), online_gain=float(online),
                lookahead_gain=float(oracle_lookahead), protected_query_alias=float(counts[0]))


if __name__ == '__main__':
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument('--output', type=Path, required=True)
    args = cli.parse_args()
    write_csv(args.output, [calculate(frames) for frames in (1, 3, 7, 14)])
