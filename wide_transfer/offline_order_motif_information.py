"""Calculate the return cost of discarding order after a complete motif."""

import argparse
from collections import defaultdict
from fractions import Fraction
from math import comb
from pathlib import Path

from confirmatory.study import write_csv


LABELS = 3
WINDOWS = 8
MIN_CORRECT = 7
MEAN_GRADE = Fraction(987, 1000)


def motif(tag):
    return tuple((tag + index) % LABELS for index in range(LABELS))


def validate_prediction_sufficiency():
    """Preserve the remaining report law in every bag state of the neutral model."""
    continuations = defaultdict(set)
    for tag in range(LABELS):
        words = motif(tag)
        for size in range(1, len(words) + 1):
            continuations[tuple(sorted(words[:size]))].add(words[size:])
    if any(len(values) != 1 for values in continuations.values()):
        raise ValueError('this count representation must predict the remaining motif exactly')
    if len({tuple(sorted(motif(tag))) for tag in range(LABELS)}) != 1:
        raise ValueError('all completed motifs must have the same counts')
    if len({motif(tag) for tag in range(LABELS)}) != LABELS:
        raise ValueError('the ordered motif must distinguish each tag')


def return_calculation():
    validate_prediction_sufficiency()
    policies = ('retain motif order', Fraction(1)), ('keep only completed counts', Fraction(1, LABELS)), (
        'uniform command at commitment', Fraction(1, 4))
    for policy, correctness in policies:
        probabilities = [(count, comb(WINDOWS, count) * correctness ** count * (1-correctness) ** (WINDOWS-count))
                         for count in range(MIN_CORRECT, WINDOWS + 1)]
        positive = sum(chance for _, chance in probabilities)
        expected = sum(Fraction(count, WINDOWS) * chance for count, chance in probabilities) * MEAN_GRADE
        yield dict(policy=policy, correctness=str(correctness), positive=str(positive),
                   positive_probability=float(positive), normalized_gain=str(expected),
                   normalized_mean_gain=float(expected))


if __name__ == '__main__':
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument('--output', type=Path, required=True)
    args = cli.parse_args()
    write_csv(args.output, list(return_calculation()))
