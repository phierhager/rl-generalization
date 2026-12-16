"""Compare independent and coupled probes of an unknown additive command effect."""

import argparse
from collections import Counter
from fractions import Fraction
from itertools import product
from math import ceil, log, log1p
from pathlib import Path

from confirmatory.study import write_csv


def paired_errors(width, shared):
    background = (1 - shared) / width**2
    outward = (width - 1) * (background + shared / width)
    inward = (width - 1) * background
    neutral = (width - 1) * (width - 2) * background
    scores = {0: Fraction(1)}
    while scores:
        following = Counter()
        for margin, probability in scores.items():
            following[margin + 1] += probability * outward
            following[margin - 1] += probability * inward
            following[margin] += probability * neutral
        scores = following
        yield sum(probability for margin, probability in scores.items() if margin < 0) + scores[0] / 2


def independently_required(hit, target):
    count = ceil(log(2 * float(target)) / log1p(-float(hit)))
    if not (1 - hit)**count <= 2 * target < (1 - hit)**(count - 1):
        raise ValueError('the independent count must pass and belong to the first crossing')
    return count


def exact_fixture(width, shared, rounds):
    """Independently enumerate observation tuples for two effects differing by one."""
    def law(effect):
        values = Counter()
        for zero, one in product(range(width), repeat=2):
            values[zero, one + effect] += Fraction(1 - shared, width**2)
            if zero == one:
                values[zero, one + effect] += Fraction(shared, width)
        return values

    left, right = law(0), law(1)
    def mass(likelihood, observed):
        result = Fraction(1)
        for pair in observed:
            result *= likelihood[pair]
        return result

    return sum(min(mass(left, observed), mass(right, observed))
               for observed in product(left.keys() | right.keys(), repeat=rounds)) / 2


def compare():
    target = Fraction('.05')
    for width, shared in product((16, 64, 256, 1024), map(Fraction, ('.05', '.10', '.50', '1'))):
        for pairs, error in enumerate(paired_errors(width, shared), 1):
            if error <= target:
                break
        yield dict(noise_width=width, shared_state_probability=float(shared),
                   balanced_independent_resets=independently_required(Fraction(1, 2 * width), target),
                   treated_independent_resets=independently_required(Fraction(1, width), target),
                   paired_resets=2 * pairs, pairs=pairs, bayes_error=float(error), exact_bayes_error=str(error))


if __name__ == '__main__':
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument('--output', type=Path, required=True)
    args = cli.parse_args()
    for width, shared in product((3, 8), map(Fraction, ('0', '.10', '.50', '1'))):
        for rounds, error in zip((1, 2), paired_errors(width, shared)):
            if error != exact_fixture(width, shared, rounds):
                raise ValueError('paired risk must match enumerated likelihoods')
    write_csv(args.output, list(compare()))
