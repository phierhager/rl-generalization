"""Forecast complete comparison counts before and after first disagreement."""

import numpy as np
from scipy.stats import binom


def power(resets, exposure, candidate_count, incumbent_count, reset_assignment=None):
    """Probability of filling both outcome quotas in a stable reset law.

    With no reset assignment, spend the first triggered comparisons on a
    preassigned order containing exactly the two quotas. Otherwise assign
    candidate probability reset_assignment independently before each reset.
    Outcomes and their safety tests are separate from these counts.
    """
    if (type(resets) is not int or resets < 0 or type(candidate_count) is not int or candidate_count < 0
            or type(incumbent_count) is not int or incumbent_count < 0 or not 0. <= exposure <= 1.
            or reset_assignment is not None and not 0. < reset_assignment < 1.):
        raise ValueError('provide valid comparison counts and independent exposure probabilities')
    required = candidate_count + incumbent_count
    if not required:
        return 1.
    if required > resets or not exposure:
        return 0.
    if reset_assignment is None:
        return float(binom.sf(required - 1, resets, exposure))

    # Summing only this binomial interval omits at most 2e-12 probability.
    low, high = binom.ppf((1e-12, 1. - 1e-12), resets, exposure).astype(int)
    counts = np.arange(max(low, required), high + 1)
    candidate = binom.sf(candidate_count - 1, counts, reset_assignment)
    excess = binom.sf(counts - incumbent_count, counts, reset_assignment)
    return min(1., max(0., float(binom.pmf(counts, resets, exposure) @ (candidate - excess))))


def minimum_resets(exposure, candidate_count, incumbent_count, target, reset_assignment=None):
    """Find the smallest fixed reset cap reaching the specified count power."""
    first = power(0, exposure, candidate_count, incumbent_count, reset_assignment)
    if not 0. < target < 1.:
        raise ValueError('the required probability must be between zero and one')
    if first >= target:
        return 0
    if not exposure:
        return None

    lower, upper = 0, candidate_count + incumbent_count
    while power(upper, exposure, candidate_count, incumbent_count, reset_assignment) < target:
        lower, upper = upper, upper * 2
    while upper - lower > 1:
        middle = (upper + lower) // 2
        if power(middle, exposure, candidate_count, incumbent_count, reset_assignment) >= target:
            upper = middle
        else:
            lower = middle
    return upper
