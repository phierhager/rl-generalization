"""Count exact offline identification power for sparse context-dependent decisions."""

import argparse
from collections import Counter
from decimal import Decimal, localcontext
from itertools import product
from math import comb, factorial
from pathlib import Path

from confirmatory.study import write_csv


CONTEXTS, BLOCKS = 4, 12
WORLDS = 1 << CONTEXTS
FULL = (1 << WORLDS) - 1
ZERO = tuple(0 for _ in range(CONTEXTS))


def counts(total, categories):
    if categories == 1:
        yield (total,)
        return
    for first in range(total + 1):
        for rest in counts(total - first, categories - 1):
            yield (first, *rest)


def multiplicity(sizes):
    value = factorial(BLOCKS)
    for size in sizes:
        value //= factorial(size)
    return value


def survivors(zeros, ones):
    rewarded = sum(1 << law for law in range(WORLDS)
                   if sum(zeros[context] if law & (1 << context) else ones[context]
                          for context in range(CONTEXTS)) <= 1)
    return (rewarded if rewarded & 1 else FULL ^ rewarded) >> 1


def compatible_independent():
    distribution = Counter()
    for sizes in counts(BLOCKS, 2 * CONTEXTS):
        distribution[survivors(sizes[::2], sizes[1::2])] += multiplicity(sizes)
    return distribution, (2 * CONTEXTS)**BLOCKS


def compatible_tables():
    distribution = Counter()
    for sizes in counts(BLOCKS, CONTEXTS):
        weight = multiplicity(sizes)
        for table in range(WORLDS):
            ones = tuple(number if table & (1 << index) else 0 for index, number in enumerate(sizes))
            zeros = tuple(number - one for number, one in zip(sizes, ones, strict=True))
            distribution[survivors(zeros, ones)] += weight
    return distribution, WORLDS * CONTEXTS**BLOCKS


def coefficients(distribution, total, hypotheses):
    """Combine equal joint-compatibility probabilities for inclusion–exclusion."""
    if sum(distribution.values()) != total:
        raise ValueError('every possible complete log must be counted exactly once')
    labels = len(hypotheses)
    projected = [0] * (1 << labels)
    for survivors, weight in distribution.items():
        mask = sum(1 << index for index, label in enumerate(hypotheses) if survivors & (1 << (label - 1)))
        projected[mask] += weight
    for index in range(labels):
        bit = 1 << index
        for subset in range(1 << labels):
            if not subset & bit:
                projected[subset] += projected[subset | bit]
    signed = Counter()
    for subset, weight in enumerate(projected):
        signed[weight] += -1 if subset.bit_count() % 2 else 1
    return {weight: coefficient for weight, coefficient in signed.items() if coefficient}


def unique(coefficients, total, episodes):
    if episodes == 0:
        return Decimal(0)
    with localcontext() as context:
        context.prec = 48
        return sum(multiplier * (Decimal(weight) / total)**episodes for weight, multiplier in coefficients.items())


def samples(coeffs, total, probability):
    low, high = 0, 1
    while unique(coeffs, total, high) < probability:
        low, high = high, 2 * high
    while high > low + 1:
        middle = (low + high) // 2
        if unique(coeffs, total, middle) >= probability:
            high = middle
        else:
            low = middle
    return high


def shared_upper():
    low_disagreement = sum(comb(BLOCKS, hits) * (CONTEXTS - 1)**(BLOCKS - hits) for hits in range(3))
    return (1. + low_disagreement / CONTEXTS**BLOCKS) / 2.


def report():
    targets = tuple(Decimal(value) for value in ('0.50', '0.80', '0.90', '0.95'))
    full, pair = tuple(range(1, WORLDS)), (WORLDS - 1,)
    for label, logger in (('independent_actions', compatible_independent), ('one_table_per_episode', compatible_tables)):
        distribution, total = logger()
        for hypothesis, target in product((full, pair), targets):
            signed = coefficients(distribution, total, hypothesis)
            episodes = samples(signed, total, target)
            yield dict(logger=label, alternative_laws=len(hypothesis), target=float(target), episodes=episodes,
                       previous=float(unique(signed, total, episodes - 1)), attained=float(unique(signed, total, episodes)),
                       one_log_probability=float(unique(signed, total, 1)),
                       ambiguous_gain_upper=.5 if hypothesis == pair else shared_upper())


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output', type=Path, required=True)
    args = parser.parse_args()
    write_csv(args.output, list(report()))
