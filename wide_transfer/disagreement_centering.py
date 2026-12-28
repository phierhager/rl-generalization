"""Enumerate gain evidence centered at the pooled return on a shared prefix."""

from argparse import ArgumentParser
from collections import Counter
from itertools import product
from pathlib import Path

from confirmatory.study import write_csv


MEANS = ((24, 30), (64, 70))
CENTERS = {'unadjusted': (0, 0), 'global_pooled': (94, 94),
           'prefix_pooled': (54, 134), 'reversed_prefix': (134, 54)}
TRIALS = 6, 24, 64
DENOMINATOR = 32


def score_distribution(centers):
    counts = Counter({0: 8})
    for history, arm, sign in product(range(2), range(2), (-1, 1)):
        score = (2 * arm - 1) * (2 * (MEANS[history][arm] + 9 * sign) - centers[history])
        counts[score] += 3
    return counts


def endpoints(distribution):
    evidence = Counter({0: 1})
    for trial in range(1, max(TRIALS) + 1):
        updated = Counter()
        for accumulated, count in evidence.items():
            for outcome, multiplicity in distribution.items():
                updated[accumulated + outcome] += count * multiplicity
        evidence = updated
        if trial in TRIALS:
            yield trial, evidence


def calculate():
    for model, centers in CENTERS.items():
        population = score_distribution(centers)
        assert sum(population.values()) == DENOMINATOR
        expected = sum(value * count for value, count in population.items()) / (100 * DENOMINATOR)
        variance = sum((value / 100 - expected) ** 2 * count for value, count in population.items()) / DENOMINATOR
        for trials, evidence in endpoints(population):
            total = DENOMINATOR ** trials
            assert sum(evidence.values()) == total
            correct = sum(count for value, count in evidence.items() if value > 0) / total
            wrong = sum(count for value, count in evidence.items() if value < 0) / total
            yield dict(model=model, trials=trials, expected_gain=expected, single_reset_variance=variance,
                       positive_when_beneficial=correct, positive_when_harmful=wrong)


if __name__ == '__main__':
    parser = ArgumentParser(description=__doc__)
    parser.add_argument('--output', type=Path, required=True)
    args = parser.parse_args()
    write_csv(args.output, list(calculate()))
