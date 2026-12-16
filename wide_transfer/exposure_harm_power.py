"""Plan exact outer safety assessments with random numbers of exposed draws."""

import numpy as np
from scipy.stats import binom

from wide_transfer.audit_checkpoint_power import zero_loss_requirement


def pass_probability(draws, exposure, true_harm, tail, risk=.05):
    """Return the probability that a fixed exact conditional harm gate passes.

    One independent draw contributes one exposure indicator and a harm
    indicator when exposed. The true risk is conditional on exposure. A zero
    exposure count does not pass. The tail is the per-cell error allowance.
    """
    if (type(draws) is not int or draws < 1 or not 0. <= exposure <= 1.
            or not 0. <= true_harm <= 1. or not 0. < tail < 1. or not 0. < risk < 1.):
        raise ValueError('provide a fixed positive draw count and valid probabilities')
    minimum = zero_loss_requirement(tail, risk)
    if draws < minimum or exposure == 0.:
        return 0.
    observed = np.arange(minimum, draws + 1)
    critical = binom.ppf(tail, observed, risk).astype(int)
    critical -= binom.cdf(critical, observed, risk) > tail
    return float(binom.pmf(observed, draws, exposure) @ binom.cdf(critical, observed, true_harm))
