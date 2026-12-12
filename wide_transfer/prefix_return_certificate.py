"""Use supported prefixes to bound return with model-based control variates."""

from dataclasses import dataclass
from math import log, sqrt

import numpy as np


@dataclass(frozen=True)
class PrefixScores:
    estimates: np.ndarray
    minimum: float
    maximum: float


def prefix_scores(rewards, actions, logging, policy, predictions, continuation, reward_limits, value_limits, cap):
    """Estimate the value of a fixed policy stopped before an unverified action.

    The logging and policy tensors contain action probabilities at each logged
    decision history. Continuation is a lower or upper bound on remaining return
    when the policy stops, chosen using only the history before the action.
    Predictions serve as clipped control variates.
    """
    rewards, logging, policy, predictions = (np.asarray(values, dtype=float) for values in (
        rewards, logging, policy, predictions))
    actions = np.asarray(actions)
    if (rewards.ndim != 2 or not rewards.size or rewards.shape != actions.shape or actions.dtype.kind not in "iu"
            or logging.ndim != 3 or logging.shape[:2] != rewards.shape or not logging.shape[2]
            or policy.shape != logging.shape or predictions.shape != logging.shape):
        raise ValueError("provide aligned trajectory, action and predictor arrays")
    if (not 1 <= cap < np.inf or not np.all((actions >= 0) & (actions < logging.shape[2]))
            or any(not np.all((probabilities >= 0) & (probabilities <= 1))
                   or not np.allclose(probabilities.sum(axis=2), 1, rtol=0, atol=1e-12)
                   for probabilities in (logging, policy))):
        raise ValueError("provide valid action probabilities and a finite prefix weight cap")
    rows = np.arange(len(rewards))
    steps = np.arange(rewards.shape[1])
    observed_propensity = logging[rows[:, None], steps, actions]
    if np.any(observed_propensity <= 0.):
        raise ValueError("the known logger assigns zero probability to a logged action")
    reward_limits, value_limits = (np.asarray(bounds, dtype=float) for bounds in (reward_limits, value_limits))
    if any(bounds.shape != (len(steps), 2) or not np.isfinite(bounds).all()
           or np.any(bounds[:, 0] > bounds[:, 1]) for bounds in (reward_limits, value_limits)):
        raise ValueError("provide finite ordered reward and predictor bounds per decision")
    boundary = np.broadcast_to(np.asarray(continuation, dtype=float), rewards.shape)
    r_min, r_max = reward_limits.T
    q_min, q_max = value_limits.T
    if (not np.all((rewards >= r_min) & (rewards <= r_max)) or not np.isfinite(predictions).all()
            or not np.all((boundary >= q_min) & (boundary <= q_max))):
        raise ValueError("the observed reward, predictor or boundary is outside its declared range")
    predictions = np.clip(predictions, q_min[None, :, None], q_max[None, :, None])
    prefix = np.ones(len(rewards))
    scores = np.zeros(len(rewards))
    for t in steps:
        logged = logging[:, t]
        proposed = policy[:, t]
        verified = (logged > 0.) & (prefix[:, None] * proposed <= cap * logged)
        used = proposed * verified
        q = predictions[:, t]
        future = (used * q).sum(axis=1) + (1 - used.sum(axis=1)) * boundary[:, t]
        scores += prefix * future
        chosen = actions[:, t]
        prefix = (prefix * used[rows, chosen]) / observed_propensity[:, t]
        scores += prefix * (rewards[:, t] - q[rows, chosen])
    lower = q_min[0] + cap * (np.minimum(q_min[1:], 0).sum() + np.minimum(r_min - q_max, 0).sum())
    upper = q_max[0] + cap * (np.maximum(q_max[1:], 0).sum() + np.maximum(r_max - q_min, 0).sum())
    if not np.isfinite([lower, upper]).all():
        raise ValueError("the proposed index cap and outcome limits give an unbounded numerical score")
    return PrefixScores(scores, float(lower), float(upper))


def _score_lower(values, minimum, maximum, tail):
    if not 0 < tail < 1:
        raise ValueError("provide a valid error allowance")
    if len(values) < 2:
        return minimum
    log_tail = log(2 / tail)
    penalty = sqrt(2 * float(np.var(values, ddof=1)) * log_tail / len(values))
    penalty += 7 * (maximum - minimum) * log_tail / (3 * (len(values) - 1))
    return max(minimum, float(np.mean(values)) - penalty)


def gain_lower(candidate, reference, tail):
    """Lower-bound a matched gain using fixed, independently assessed policies."""
    if candidate.estimates.shape != reference.estimates.shape:
        raise ValueError("provide paired evaluation scores")
    return _score_lower(candidate.estimates - reference.estimates, candidate.minimum - reference.maximum,
                        candidate.maximum - reference.minimum, tail)


def harm_upper(binary_loss, tail):
    """Upper-bound harm from terminal loss scores with conservative stopping values."""
    lower = _score_lower(-binary_loss.estimates, -binary_loss.maximum, -binary_loss.minimum, tail)
    return min(1., max(0., -lower))
