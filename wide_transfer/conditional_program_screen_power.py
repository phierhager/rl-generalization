"""Exact ranking power and paid budgets for balanced binary policy screens."""

import argparse
from itertools import product
from pathlib import Path

from scipy.stats import binom, nbinom

from confirmatory.study import write_csv


COMPLETE, RETREAT = 104, 2
MARGINS, DISAGREEMENT = (.05, .10, .20, .25, .35, .50), (1., .50, .20, .10, .05)
TARGETS = .90, .95


def precision(repeats, margin):
    """Choose the higher-mean Bernoulli policy and randomize ties."""
    success = .5 + margin/2
    return float(binom.sf(repeats, 2*repeats, success) + .5*binom.pmf(repeats, 2*repeats, success))


def minimum_repeats(margin, target):
    high = 1
    while precision(high, margin) < target:
        high *= 2
    low = high//2
    while high-low > 1:
        midpoint = (high+low)//2
        if precision(midpoint, margin) >= target:
            high = midpoint
        else:
            low = midpoint
    return high


def deadline(margin, disagreement, target):
    """Search fixed triggered counts, guessing when the deadline prevents completion."""
    repeats = minimum_repeats(margin, target)
    best = float('inf'), None, None
    while 2*repeats*COMPLETE < best[0]:
        informative = 2*repeats
        needed = (target-.5)/(precision(repeats, margin)-.5)
        if disagreement == 1 or needed < 1:
            agreements = 0 if disagreement == 1 else int(nbinom.ppf(needed, informative, disagreement))
            charge = COMPLETE*informative + RETREAT*agreements
            if charge < best[0]:
                best = charge, informative, agreements
        repeats += 1
    return best


def rows():
    for margin, disagreement, target in product(MARGINS, DISAGREEMENT, TARGETS):
        unconditioned = disagreement*margin
        repeats = minimum_repeats(unconditioned, target)
        charge, informative, agreements = deadline(margin, disagreement, target)
        yield dict(conditional_gap=margin, disagreement=disagreement, unconditional_gap=unconditioned,
                   target_accuracy=target, all_return_accuracy_at_eight=precision(8, unconditioned),
                   triggered_accuracy_at_eight=precision(8, margin), full_outcomes=2*repeats,
                   full_interactions=2*repeats*COMPLETE, triggered_outcomes=informative,
                   triggered_max_agreements=agreements, triggered_deadline=charge)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output', type=Path, required=True)
    args = parser.parse_args()
    write_csv(args.output, list(rows()))
