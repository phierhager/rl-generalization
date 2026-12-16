"""Bound constant-role harm using the raw-loss count distribution."""

from math import fsum

import numpy as np

from wide_transfer.role_averaged_harm import HarmBound
from wide_transfer.study import upper_binomial


def upper_harm(raw_loss_counts, live_probability, leases, tail):
    """Integrate independent role coins and bound each nested count event.

    Raw losses must come from independent role-blind draws. Count at most
    the first loss in each lease. The fixed role coin is independent of the
    raw trace. Test every count event with error proportional to its weight.
    """
    counts = np.asarray(raw_loss_counts)
    if (counts.ndim != 1 or not counts.size or counts.dtype.kind not in 'iu' or type(leases) is not int or leases < 1
            or np.any((counts < 0) | (counts > leases)) or not 0. <= live_probability <= 1. or not 0. < tail < 1.):
        raise ValueError('provide independent counts within the frozen lease and role budgets')
    weights = tuple(live_probability * (1. - live_probability) ** index for index in range(leases))
    total_weight = fsum(weights)
    if not total_weight:
        return HarmBound(0., 0.)
    averages, uppers = [], []
    for index, weight in enumerate(weights, 1):
        if weight == 0.:
            continue
        hits = int(np.count_nonzero(counts >= index))
        allowance = tail * (weight / total_weight)
        upper = upper_binomial(hits, len(counts), allowance) if allowance else 1.
        averages.append(weight * hits / len(counts))
        uppers.append(weight * upper)
    return HarmBound(fsum(averages), min(1., fsum(uppers)))
