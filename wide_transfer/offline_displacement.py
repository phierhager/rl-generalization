"""Select conservative policy displacement using an independent log of public histories."""

from dataclasses import dataclass

import numpy as np

from wide_transfer.paired_trajectory_certificate import certify_paired, paired_harm_upper, replay_disagreement_bounds
from wide_transfer.substitution_frontier import best_mixture


@dataclass(frozen=True)
class PolicyBounds:
    gain_lower: float
    episode_harm_upper: float
    disagreement_lower: float
    disagreement_upper: float


@dataclass(frozen=True)
class Selection:
    policies: tuple[str, ...]
    probabilities: tuple[float, ...]
    bounds: tuple[PolicyBounds, ...]
    shared_continuation_at: int | None
    certified: bool


def select(payouts, actions, logger, lengths, reference, proposals, *, reference_harm_upper, harm_below,
           gain_target, risk_limit, alpha, cap, shared_continuation_at=None):
    """Maximize the certified chance of making any distinct command.

    Proposals and the reference are deterministic command predictions at the
    actual logged histories. They must be frozen before evaluating this log.
    When a boundary is supplied, each offered policy is the proposal up to
    that command count followed by the same reference at the ensuing public
    history. Logger entries are exact propensities or simultaneous upper
    bounds. Reference risk and propensity confidence allowances are external
    to alpha. Harm is capped marginally and conditional on any changed command.
    """
    payouts, actions, logger, lengths, reference = (np.asarray(values) for values in (
        payouts, actions, logger, lengths, reference))
    if (actions.ndim != 2 or not actions.size or actions.shape != logger.shape or actions.shape != reference.shape
            or lengths.shape != (len(actions),) or lengths.dtype.kind not in "iu"
            or not np.all((lengths >= 0) & (lengths <= actions.shape[1]))
            or payouts.shape != lengths.shape or not np.all((payouts >= 0) & (payouts <= 1))
            or not proposals or "reference" in proposals or not 0 < alpha < 1 or not 1 <= cap < np.inf
            or not 0 < gain_target <= 1 or not 0 <= reference_harm_upper <= risk_limit <= 1 or not 0 <= harm_below <= 1):
        raise ValueError("provide complete aligned logs, a frozen bank, and a valid gain and harm target")
    if shared_continuation_at is not None and (type(shared_continuation_at) is not int
                                               or not 1 <= shared_continuation_at <= actions.shape[1]):
        raise ValueError("the fixed continuation boundary must lie within the logged horizon")

    times = np.arange(actions.shape[1])
    active = times < lengths[:, None]
    if not np.all((logger[active] > 0) & (logger[active] <= 1)):
        raise ValueError("each recorded command needs a positive logging propensity")
    log_probabilities = np.log(np.where(active, logger, 1.)).sum(axis=1)
    behavior = np.exp(np.maximum(log_probabilities, np.log(np.finfo(float).tiny)))
    reference_path = np.all((actions == reference) | ~active, axis=1)
    losses = payouts < harm_below
    possible_prefix = times < shared_continuation_at if shared_continuation_at is not None else True
    replay_lengths = np.minimum(lengths, shared_continuation_at) if shared_continuation_at is not None else lengths
    tail = alpha / (3 * len(proposals))
    bounds = [PolicyBounds(0., reference_harm_upper, 0., 0.)]
    for candidate in proposals.values():
        candidate = np.asarray(candidate)
        if candidate.shape != actions.shape:
            raise ValueError("every proposal must predict a command on each logged history")
        executed = np.where(possible_prefix, candidate, reference)
        candidate_path = np.all((actions == executed) | ~active, axis=1)
        exposure = replay_disagreement_bounds(actions, executed, reference, logger, replay_lengths, cap, tail)
        gain = certify_paired(payouts, candidate_path, reference_path, behavior, 0., 1., cap, tail, exposure.upper)
        harm = paired_harm_upper(losses, candidate_path, reference_path, behavior, reference_harm_upper, cap, tail,
                                distance_upper=exposure.upper)
        bounds.append(PolicyBounds(gain.gain_lower, harm, exposure.lower, exposure.upper))

    gains = [candidate.gain_lower for candidate in bounds]
    harms = [candidate.episode_harm_upper for candidate in bounds]
    exposure = [candidate.disagreement_lower for candidate in bounds]
    mixture = best_mixture(exposure, gains, harms, exposure, [0., *harms[1:]], gain_target, risk_limit)
    probabilities = tuple(mixture.tolist()) if mixture is not None else (1., *(0. for _ in proposals))
    return Selection(("reference", *proposals), probabilities, tuple(bounds), shared_continuation_at, mixture is not None)
