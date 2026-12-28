"""Calculate how much a threshold outcome identifies about a latent action assignment."""

import argparse
from collections import Counter
from fractions import Fraction
from itertools import permutations, product
from math import ceil, comb, log2
from pathlib import Path

from confirmatory.study import write_csv


CUES, MENU = 3, tuple(range(4))


def counts(horizon):
    for first in range(horizon + 1):
        for second in range(horizon - first + 1):
            third = horizon - first - second
            mass = Fraction(comb(horizon, first) * comb(horizon - first, second), CUES**horizon)
            yield (first, second, third), mass


def outcomes(assignment, combinations, minimum, support):
    positive, identified, expected_surviving = Fraction(0), Fraction(0), Fraction(0)
    information = 0.
    initial = len(support)
    for cue_counts, probability in combinations:
        terminal = Counter()
        for hypothesis in support:
            hits = sum(amount for planned, correct, amount in zip(assignment, hypothesis, cue_counts, strict=True)
                       if planned == correct)
            terminal[hits if hits >= minimum else 0] += 1
        for score, survivors in terminal.items():
            mass = probability * Fraction(survivors, initial)
            positive += mass * bool(score)
            identified += mass * (survivors == 1)
            expected_surviving += mass * survivors
            information += float(mass) * log2(initial / survivors)
    return positive, identified, expected_surviving, information


def evaluate(horizon):
    minimum = ceil(.75 * horizon)
    supported = tuple(permutations(MENU, CUES))
    distributions = tuple(counts(horizon))
    designs = dict(pooled=((action,) * CUES for action in MENU),
                   independent=product(MENU, repeat=CUES), coordinated=permutations(MENU, CUES))
    for logger, queue in designs.items():
        results = [outcomes(assignment, distributions, minimum, supported) for assignment in queue]
        probability, identified, surviving, information = [sum(column)/len(results) for column in zip(*results, strict=True)]
        yield dict(horizon=horizon, minimum=minimum, logger=logger, candidate_maps=len(supported),
                   informative_payoff_fraction=str(probability), informative_payoff=float(probability),
                   fully_identified=float(identified), remaining_maps=float(surviving), information_bits=information)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output', type=Path, required=True)
    args = parser.parse_args()
    write_csv(args.output, [row for horizon in (4, 8, 12, 16, 24, 32) for row in evaluate(horizon)])
