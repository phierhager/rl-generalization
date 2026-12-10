"""Certify baseline-relative gain from signed trajectory overlap."""

from dataclasses import dataclass
from math import log, log1p

import numpy as np


@dataclass(frozen=True)
class PairedTrajectoryCertificate:
    directional_credit_lower: float
    policy_distance_upper: float
    gain_lower: float


@dataclass(frozen=True)
class DisagreementBounds:
    lower: float
    upper: float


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


def _path_probabilities(candidate, reference, behavior):
    candidate, reference, behavior = (np.asarray(values, dtype=float) for values in (candidate, reference, behavior))
    if (candidate.ndim != 1 or not candidate.size or candidate.shape != reference.shape or candidate.shape != behavior.shape
            or any(not np.all((values >= 0) & (values <= 1)) for values in (candidate, reference))
            or not np.all((behavior > 0) & (behavior <= 1))):
        raise ValueError("provide aligned action-path probabilities with positive logging probability")
    return candidate, reference, behavior


def _overlap_score(candidate, reference, denominator):
    return np.minimum(np.minimum(candidate, reference), denominator) / denominator


def prefix_distance_upper(candidate_probabilities, reference_probabilities, behavior_probabilities, cap, tail):
    """Bound total variation of two prefix laws from fixed-policy action propensities.

    Each array contains one product of action probabilities up to the
    specified prefix on each independent logged episode. A common conditional
    continuation makes the result an upper bound for the full policy laws.
    Logging propensities may be replaced by simultaneous upper bounds.
    """
    candidate, reference, behavior = _path_probabilities(candidate_probabilities, reference_probabilities,
                                                         behavior_probabilities)
    if not 1 <= cap < np.inf or not 0 < tail < 1:
        raise ValueError("provide a finite overlap cap and a valid error allowance")
    matched = _overlap_score(candidate, reference, cap * behavior)
    return 1 - min(1., cap * _mean_lower(matched, tail))


def first_disagreement_bounds(disagreement, shared_completion, behavior_probabilities, cap, tail):
    """Bound first-disagreement probability for two fixed deterministic policies.

    Replay both controllers along logged actions up to their first different
    proposed command. Mark that event before executing the logged command at
    that history. Mark shared completion if the log follows both controllers
    through termination. Keep both flags false when the log leaves the shared
    history before either event. Each weight uses only logging propensities of
    the actions preceding the marked event, including a terminal action for
    shared completion. Simultaneous upper bounds on those logging path
    probabilities give conservative scores.
    """
    disagreement, shared_completion = np.asarray(disagreement), np.asarray(shared_completion)
    behavior = np.asarray(behavior_probabilities, dtype=float)
    if (behavior.ndim != 1 or not behavior.size or not 1 <= cap < np.inf or not 0 < tail / 2 < .5
            or not np.all((behavior > 0) & (behavior <= 1))
            or any(event.shape != behavior.shape or event.dtype.kind != "b" for event in (disagreement, shared_completion))
            or np.any(disagreement & shared_completion)):
        raise ValueError("provide exclusive logged stopping events and finite positive logging propensities")
    weight = 1. / np.maximum(1., cap * behavior)
    lower = min(1., cap * _mean_lower(weight * disagreement, tail / 2))
    upper = 1 - min(1., cap * _mean_lower(weight * shared_completion, tail / 2))
    return DisagreementBounds(lower, upper) if lower <= upper else DisagreementBounds(0., 1.)


def replay_disagreement_bounds(actions, candidate, reference, logging, lengths, cap, tail):
    """Compute the stopped bound directly on rectangular logs of deterministic commands.

    Candidate and reference entries are their commands on the logged history
    before each action. Lengths stop at actual termination or at a fixed
    boundary after which the policies have the same continuation. Logging
    entries are propensities of the observed actions at those histories.
    """
    actions, candidate, reference, logging, lengths = (np.asarray(values) for values in (
        actions, candidate, reference, logging, lengths))
    if (actions.ndim != 2 or not actions.size or not 1 <= cap < np.inf
            or any(array.shape != actions.shape for array in (candidate, reference, logging))
            or lengths.shape != (len(actions),) or lengths.dtype.kind not in "iu"
            or not np.all((lengths >= 0) & (lengths <= actions.shape[1]))):
        raise ValueError("provide one aligned command and propensity matrix for complete logged prefixes")
    lengths = lengths.astype(np.intp, copy=False)
    logging = logging.astype(float, copy=False)
    times = np.arange(actions.shape[1])
    active = times < lengths[:, None]
    props = logging[active]
    if not np.all((props > 0) & (props <= 1)):
        raise ValueError("the logger must assign positive probability to each observed action")
    different = candidate != reference
    stops = active & (different | (actions != candidate))
    stop = np.minimum(lengths, np.where(stops, times, actions.shape[1]).min(axis=1))
    disagreement = (stop < lengths) & different[np.arange(len(actions)), np.minimum(stop, actions.shape[1] - 1)]
    shared_completion = stop == lengths
    logged_prefix = np.where(times < stop[:, None], logging, 1.)
    log_probability = np.log(logged_prefix).sum(axis=1)
    clipped_probability = np.exp(np.maximum(log_probability, -np.log(cap)))
    return first_disagreement_bounds(disagreement, shared_completion, clipped_probability, cap, tail)


def certify_paired(payouts, candidate_probabilities, reference_probabilities, behavior_probabilities,
                   minimum, maximum, cap, tail, distance_upper=1.0, activation=None):
    """Bound expected gain of two fixed policies from a common independent log.

    Each path probability is the product of action propensities computed on an
    observed history under that policy. The optional external distance bound
    bounds total variation between the policies' trajectory laws. If activation
    is given, it marks a reset event outside which the policies agree everywhere.
    The logging path probabilities may be simultaneous upper bounds.
    """
    candidate, reference, behavior = _path_probabilities(candidate_probabilities, reference_probabilities,
                                                         behavior_probabilities)
    payouts = np.asarray(payouts, dtype=float)
    if payouts.shape != candidate.shape:
        raise ValueError("provide one payout per logged trajectory")
    width = maximum - minimum
    if (not 0 < width < np.inf or not 1 <= cap < np.inf or not 0 < tail < 1 or not 0 <= distance_upper <= 1
            or not np.all((payouts >= minimum) & (payouts <= maximum))):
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
    matched = _overlap_score(candidate, reference, clipped_denominator)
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


def paired_harm_upper(losses, candidate_probabilities, reference_probabilities, behavior_probabilities,
                      reference_harm_upper, cap, tail, *, distance_upper=1.0):
    """Bound a candidate's marginal chance of a prespecified binary loss event.

    The reference risk and supplied distance bound must be valid on the joint
    confidence event. The paired score estimates the change in marginal risk.
    """
    losses = np.asarray(losses, dtype=float)
    if not 0 <= reference_harm_upper <= 1 or not np.all((losses == 0) | (losses == 1)):
        raise ValueError("provide a valid reference risk bound and binary loss outcomes")
    difference = certify_paired(losses, reference_probabilities, candidate_probabilities, behavior_probabilities,
                                0., 1., cap, tail, distance_upper)
    return min(1., max(0., reference_harm_upper - difference.gain_lower))
