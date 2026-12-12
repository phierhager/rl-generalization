"""Estimate operational harm while integrating out randomized role assignments."""

from dataclasses import dataclass

import numpy as np

from online_split_audit import lower_mean


@dataclass(frozen=True)
class HarmBound:
    mean: float
    upper: float


def upper_harm(raw_loss_counts, live_probability, leases, tail):
    """Bound marginal operational harm from independent raw monitoring records.

    The learner must execute the same policy for either role. The randomized
    roles affect accounting only, including after an alarm. Count the first
    raw loss from each lease before the fixed evaluation clock. Assignment to
    operation is independent of the entire role-blind raw trace.
    """
    counts = np.asarray(raw_loss_counts)
    if (counts.ndim != 1 or not counts.size or counts.dtype.kind not in "iu" or type(leases) is not int or leases < 1
            or not np.all((0 <= counts) & (counts <= leases)) or not 0 <= live_probability <= 1 or not 0 < tail < 1):
        raise ValueError("provide one bounded count of role-blind loss events per independent draw")
    span = 1. - (1. - live_probability) ** leases
    if span == 0.:
        return HarmBound(0., 0.)
    probabilities = 1. - (1. - live_probability) ** counts
    upper = span * (1. - lower_mean(1. - probabilities / span, tail))
    return HarmBound(float(probabilities.mean()), upper)
