"""Check whether a protected challenge actually changes a fixed policy's failure rate."""

from dataclasses import dataclass

import numpy as np
from scipy.stats import binom

from wide_transfer.stochastic_effects import lower_event
from wide_transfer.study import upper_binomial


@dataclass(frozen=True)
class Evidence:
    pairs: int
    challenge_only: int
    ordinary_only: int
    rate_difference: float
    lower_difference: float
    positive_effect_p: float


def measure(ordinary, challenge, alpha):
    """Use independent paired episodes of the same frozen protected policy.

    Each entry records the same prespecified binary loss event. The ordering
    of a pair cannot affect its law. Condition on pairs where the two modes
    disagree to test for amplification, then combine a bound on the chance
    of disagreement with a bound on the direction of that disagreement.
    """
    ordinary, challenge = (np.asarray(values) for values in (ordinary, challenge))
    if (ordinary.ndim != 1 or not ordinary.size or ordinary.shape != challenge.shape
            or ordinary.dtype.kind != "b" or challenge.dtype.kind != "b" or not 0 < alpha < 1):
        raise ValueError("provide matched binary complete outcomes and a valid error allowance")
    increased = int(np.count_nonzero(challenge & ~ordinary))
    decreased = int(np.count_nonzero(ordinary & ~challenge))
    discordant = increased + decreased
    pairs = len(ordinary)
    err = alpha / 3
    d_lower = lower_event(discordant, pairs, err)
    d_upper = upper_binomial(discordant, pairs, err)
    signed_lower = 2 * lower_event(increased, discordant, err) - 1.
    p = float(binom.sf(increased - 1, discordant, .5)) if discordant else 1.
    return Evidence(pairs, increased, decreased, (increased - decreased) / pairs,
                    min(d_lower * signed_lower, d_upper * signed_lower), p)


def independent_pair_power(ordinary_risk, challenge_risk, pairs, alpha):
    """Plan the exact one-sided detection test under independent reset outcomes."""
    if (not 0 <= ordinary_risk <= 1 or not 0 <= challenge_risk <= 1 or type(pairs) is not int
            or pairs < 1 or not 0 < alpha < 1):
        raise ValueError("provide binary risks and a valid fixed test plan")
    increased = challenge_risk * (1. - ordinary_risk)
    decreased = ordinary_risk * (1. - challenge_risk)
    discordant = increased + decreased
    if not discordant:
        return 0.
    sizes = np.arange(pairs + 1)
    cutoff = binom.isf(alpha, sizes, .5)
    return float(binom.pmf(sizes, pairs, discordant) @ binom.sf(cutoff, sizes, increased / discordant))
