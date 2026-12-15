"""Compute exact test budgets when one decision matters only on a completed plan."""

import argparse
from itertools import product
from math import ceil, log, log1p
from pathlib import Path

from scipy.stats import binom

from confirmatory.study import write_csv


def randomized_power(trials, null, target, alpha):
    cutoff = int(binom.isf(alpha, trials, null))
    tail = binom.sf(cutoff, trials, null)
    mass = binom.pmf(cutoff, trials, null)
    randomization = min(1., max(0., (alpha-tail)/mass)) if mass else 0.
    return binom.sf(cutoff, trials, target) + randomization*binom.pmf(cutoff, trials, target)


def minimum_probes(null, target, alpha, required_power):
    if null == 0.:
        return 1 if target == 1. else ceil(log(1.-required_power)/log1p(-target))
    lower, upper = 0, 1
    while randomized_power(upper, null, target, alpha) < required_power:
        lower, upper = upper, 2*upper
    while upper-lower > 1:
        median = (lower+upper)//2
        if randomized_power(median, null, target, alpha) < required_power:
            lower = median
        else:
            upper = median
    return upper


def rows():
    power = .95
    for horizon, remaining_success, noise, candidates in product((4, 8, 16, 32, 64), (.90, .97), (0., .02), (1, 32)):
        relevant = remaining_success**(horizon-1)
        alternate = noise+(1.-noise)*relevant
        alpha = .05/candidates
        yield dict(horizon=horizon, other_step_success=remaining_success, relevant_terminal_probability=relevant,
                   false_completion=noise, alternate_completion=alternate, candidate_count=candidates,
                   candidate_false_positive=alpha, detection_target=power,
                   minimum_protected_trials=minimum_probes(noise, alternate, alpha, power))


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output', type=Path, required=True)
    args = parser.parse_args()
    write_csv(args.output, list(rows()))
