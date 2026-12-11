"""Separate model error before policy disagreement from continuation error."""

from dataclasses import dataclass

import numpy as np


@dataclass(frozen=True)
class GainError:
    nominal_gain: float
    comparison_gain: float
    prefix_error: float
    continuation_error: float
    prefix_upper: float
    continuation_upper: float


def _contrast(transitions, rewards, candidate, reference):
    horizon, states, _, _ = transitions.shape
    values = np.zeros((2, horizon + 1, states))
    state = np.arange(states)
    for index, policy in enumerate((candidate, reference)):
        for time in range(horizon - 1, -1, -1):
            command = policy[time]
            values[index, time] = rewards[time, state, command] + transitions[time, state, command] @ values[index, time + 1]
    return values[0] - values[1]


def decompose(nominal, comparison, candidate, reference, initial):
    """Evaluate a fixed pair of finite horizon policies on two compatible public spaces.

    Each model supplies its transition and reward arrays. An available public
    state must contain the history needed to replay the candidate and reference.
    No shared prefix can earn a baseline-relative instantaneous reward.
    """
    transitions, rewards = (np.asarray(item, dtype=float) for item in nominal)
    alternate, other_rewards = (np.asarray(item, dtype=float) for item in comparison)
    candidate, reference, initial = np.asarray(candidate), np.asarray(reference), np.asarray(initial, dtype=float)
    if (transitions.ndim != 4 or min(transitions.shape) < 1 or transitions.shape != alternate.shape
            or transitions.shape[1] != transitions.shape[-1] or rewards.shape != transitions.shape[:-1]
            or other_rewards.shape != rewards.shape or initial.shape != (transitions.shape[1],)
            or not all(np.all(np.isfinite(item)) for item in (rewards, other_rewards))):
        raise ValueError('use two models with shared decision, state, and action spaces')
    for policy in (candidate, reference):
        if (policy.shape != rewards.shape[:2] or policy.dtype.kind not in 'iu'
                or np.any(policy < 0) or np.any(policy >= rewards.shape[-1])):
            raise ValueError('each frozen policy needs one legal command at every public state and time')
    for probabilities in (transitions, alternate, initial):
        if (not np.all((probabilities >= 0.) & (probabilities <= 1.))
                or not np.allclose(probabilities.sum(axis=-1), 1., rtol=0., atol=1e-12)):
            raise ValueError('each history law requires normalized transition probabilities')

    first = _contrast(transitions, rewards, candidate, reference)
    second = _contrast(alternate, other_rewards, candidate, reference)
    live = initial.copy()
    prefix_error = continuation_error = prefix_upper = continuation_upper = 0.
    states = np.arange(len(initial))
    for time, (left, right) in enumerate(zip(candidate, reference, strict=True)):
        agree = left == right
        gap = second[time] - first[time]
        boundary = live * ~agree
        continuation_error += boundary @ gap
        continuation_upper += boundary @ abs(gap)
        retained = live * agree
        kernel = alternate[time, states, left]
        delta = kernel - transitions[time, states, left]
        prefix_error += retained @ (delta @ first[time + 1])
        prefix_upper += retained @ (.5 * abs(delta).sum(axis=1) * np.ptp(first[time + 1]))
        live = retained @ kernel
    return GainError(float(initial @ first[0]), float(initial @ second[0]), float(prefix_error), float(continuation_error),
                     float(prefix_upper), float(continuation_upper))
