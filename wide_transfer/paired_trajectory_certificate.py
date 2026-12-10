"""Certify baseline-relative gain from signed trajectory overlap."""

from dataclasses import dataclass
from math import log, log1p

import numpy as np


@dataclass(frozen=True)
class PairedTrajectoryCertificate:
    directional_credit_lower: float
    policy_distance_upper: float
    gain_lower: float


def _mean_lower(values, tail):
    """Invert the fixed-sample Bernoulli KL bound for a bounded mean."""
    sample = float(np.mean(values))
    low, high = 0., sample
    target = -log(tail) / len(values)
    if sample == 1.:
        return tail ** (1 / len(values))
    for _ in range(40):
        middle = (low + high) / 2
        if middle == 0.:
            break
        divergence = sample * (log(sample) - log(middle))
        divergence += (1 - sample) * (log1p(-sample) - log1p(-middle))
        if divergence > target:
            low = middle
        else:
            high = middle
    return low


def certify_paired(payouts, candidate_probabilities, reference_probabilities, behavior_probabilities,
                   minimum, maximum, cap, tail, distance_upper=1.0, activation=None):
    """Bound expected gain of two fixed policies from a common independent log.

    Each path probability is the product of action propensities computed on an
    observed history under that policy. The optional external distance bound
    bounds total variation between the policies' trajectory laws. If activation
    is given, it marks a reset event outside which the policies agree everywhere.
    """
    payouts, candidate, reference, behavior = (np.asarray(values, dtype=float) for values in (
        payouts, candidate_probabilities, reference_probabilities, behavior_probabilities))
    if (payouts.ndim != 1 or payouts.size == 0
            or any(values.shape != payouts.shape for values in (candidate, reference, behavior))):
        raise ValueError("provide one payout and three action-path probabilities per trajectory")
    width = maximum - minimum
    if (not 0 < width < np.inf or not 1 <= cap < np.inf or not 0 < tail < 1 or not 0 <= distance_upper <= 1
            or not np.all((payouts >= minimum) & (payouts <= maximum))
            or any(not np.all((values >= 0) & (values <= 1)) for values in (candidate, reference))
            or not np.all((behavior > 0) & (behavior <= 1))):
        raise ValueError("the log or certificate assumptions are outside their bounded range")
    error = tail / (2 if activation is None else 5)
    if error == 0.:
        raise ValueError("the error allowance is below numerical precision")
    if activation is not None:
        activation = np.asarray(activation)
        if activation.shape != payouts.shape or activation.dtype.kind != "b":
            raise ValueError("provide a Boolean reset event for each logged trajectory")
        if not np.all(candidate[~activation] == reference[~activation]):
            raise ValueError("observed propensities contradict the claimed activation event")
        activation_upper = 1 - _mean_lower(~activation, error)
        distance_upper = min(distance_upper, activation_upper)
    normalized_payout = (payouts - minimum) / width
    clipped_denominator = cap * behavior
    signed = candidate - reference
    matched = np.minimum(np.minimum(candidate, reference), clipped_denominator) / clipped_denominator
    relevance = np.where(signed >= 0, normalized_payout, 1 - normalized_payout)
    credit = relevance * np.minimum(np.abs(signed), clipped_denominator) / clipped_denominator
    upper = min(distance_upper, 1 - min(1.0, cap * _mean_lower(matched, error)))
    lower = min(2 * upper, cap * _mean_lower(credit, error))
    gain = lower - upper
    if activation is not None and np.any(activation):
        activation_lower = _mean_lower(activation, error)
        contribution = np.minimum(candidate, reference) + np.abs(signed) * relevance
        conditional = np.minimum(contribution[activation], clipped_denominator[activation])
        conditional /= clipped_denominator[activation]
        margin = cap * _mean_lower(conditional, error) - 1
        gain = min(upper, max(gain, min(margin * activation_lower, margin * activation_upper)))
    return PairedTrajectoryCertificate(lower, upper, width * gain)
