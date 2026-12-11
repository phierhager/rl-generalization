"""Measure external validity using independent held-out families as the trials."""

from math import ceil, log, log1p

from scipy.stats import binom

from wide_transfer.stochastic_effects import lower_event


def family_pass_lower(confirmed, sampled, *, false_confirmation, tail):
    """Lower-bound the proportion of a declared population that clears every gate.

    Each family and its inner evaluation are independent draws made under
    one frozen sampling and evaluation protocol. For every family failing
    any required gate, false_confirmation bounds the chance of confirming
    it. The observed confirmation rate can be lower than the true pass rate.
    """
    if (type(confirmed) is not int or type(sampled) is not int or not 0 <= confirmed <= sampled or sampled == 0
            or not 0. <= false_confirmation < 1. or not 0. < tail < 1.):
        raise ValueError('provide whole-family counts and valid error allowances')
    observed = lower_event(confirmed, sampled, tail)
    return max(0., (observed - false_confirmation) / (1. - false_confirmation))


def all_confirmed_draws(target, *, false_confirmation, tail):
    """Plan a fixed cohort that can reach the target if every family confirms."""
    if not 0. < target < 1. or not 0. <= false_confirmation < 1. or not 0. < tail < 1.:
        raise ValueError('provide a population target and valid error allowances')
    gap = (1. - false_confirmation) * (1. - target)
    log_cutoff = log1p(-gap) if gap <= .5 else log(false_confirmation + (1. - false_confirmation) * target)
    return ceil(log(tail) / log_cutoff)


def confirmation_power(sampled, target, true_rate, sensitivity, *, false_confirmation, tail):
    """Plan conservative power given true transfer and true-family confirmation rates."""
    if (type(sampled) is not int or sampled < 1 or not 0. < target < 1.
            or not 0. <= true_rate <= 1. or not 0. <= sensitivity <= 1.
            or not 0. <= false_confirmation < 1. or not 0. < tail < 1.):
        raise ValueError('provide the declared family population rates and a fixed cohort size')
    null_rate = target + (1. - target) * false_confirmation
    cutoff = int(binom.isf(tail, sampled, null_rate)) + 1
    alternative_rate = true_rate * sensitivity
    return cutoff, float(binom.sf(cutoff - 1, sampled, alternative_rate))
