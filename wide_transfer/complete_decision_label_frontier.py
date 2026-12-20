"""Compute the acquisition ceiling for independently relabeled complete decisions."""

import argparse
from collections import Counter
from functools import cache
from itertools import permutations, product
from math import comb, fsum, prod
from pathlib import Path

import numpy as np
from scipy.stats import binom

from confirmatory.study import write_csv
from wide_transfer.live_selective_serial_recovery_external_tasks import (
    BottleneckRelay, PublicCribbage, native_merits, relay_score,
)


CLOCKS = (0, 8, 16, 32, 64, 128, 256, 512, 1024, 2048, 4096, 8192, 16384)
TARGETS = (.80, .90, .95)


def labeled_curve(payoffs):
    """Average the best posterior decision over samples without replacement."""
    values, counts = zip(*sorted(Counter(payoffs).items()), strict=True)
    size = len(payoffs)
    total = fsum(payoffs)
    subsets = [[] for _ in range(size)]
    for selected in product(*(range(count + 1) for count in counts)):
        observed = sum(selected)
        if observed == size:
            continue
        weight = prod(comb(count, used) for count, used in zip(counts, selected, strict=True))
        remaining = (total - fsum(value * used for value, used in zip(values, selected, strict=True))) / (size - observed)
        best_seen = max((value for value, used in zip(values, selected, strict=True) if used), default=0.)
        subsets[observed].append(weight * max(best_seen, remaining))
    return tuple(fsum(terms) / comb(size, n) for n, terms in enumerate(subsets)) + (values[-1],)


@cache
def lot_probability_curve(payoff_rows):
    rows = np.asarray([labeled_curve(row) for row in payoff_rows])
    averaged = rows.mean(axis=0)
    if np.any(np.diff(averaged) < -1.e-12) or abs(averaged[-1] - 1.) > 1.e-12:
        raise ValueError('additional exact labels must improve the decision up to the known unit oracle')
    return averaged


def gain(curve, groups, lots, resets):
    programs = len(curve) - 1
    samples = lots * resets
    masses = binom.pmf(np.arange(programs), samples, 1. / groups)
    saturated = binom.sf(programs - 1, samples, 1. / groups)
    if abs(masses.sum() + saturated - 1.) > 1.e-10:
        raise ValueError('the visit probabilities must sum to one')
    return float(masses @ curve[:-1] + saturated * curve[-1])


def first_crossing(curve, groups, lots, target):
    low, high = -1, 1
    while gain(curve, groups, lots, high) < target:
        low, high = high, high * 2
    while high - low > 1:
        middle = (low + high) // 2
        if gain(curve, groups, lots, middle) >= target:
            high = middle
        else:
            low = middle
    return high


def sources():
    relay = []
    plans = tuple(permutations(range(4)))
    for template in range(5):
        merits = tuple(relay_score((template, 0, 0), plan, 'objective') for plan in plans)
        relay.append(tuple(value / max(merits) for value in merits))
    pegs = tuple(native_merits(packet, 'actions') for packet in range(192))
    return (
        ('cribbage_independent_packets', PublicCribbage, len(pegs), pegs),
        ('relay_independent_readouts', BottleneckRelay, len(relay) * 24 * 24, tuple(relay)),
        ('relay_supplied_equivalence', BottleneckRelay, len(relay), tuple(relay)),
    )


def calculate():
    for case, task, groups, score_rows in sources():
        curve = lot_probability_curve(score_rows)
        for resets in CLOCKS:
            yield dict(case=case, groups=groups, lots=task.lots, programs=len(curve) - 1, target='',
                       resets=resets, charged=resets * (task.horizon + 1),
                       gain_ceiling=gain(curve, groups, task.lots, resets))
        for target in TARGETS:
            resets = first_crossing(curve, groups, task.lots, target)
            yield dict(case=case, groups=groups, lots=task.lots, programs=len(curve) - 1, target=target,
                       resets=resets, charged=resets * (task.horizon + 1),
                       gain_ceiling=gain(curve, groups, task.lots, resets))


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output', type=Path, required=True)
    args = parser.parse_args()
    write_csv(args.output, list(calculate()))
