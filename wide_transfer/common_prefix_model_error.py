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


def _check_law(probabilities):
    if (not np.all((probabilities >= 0.) & (probabilities <= 1.))
            or not np.allclose(probabilities.sum(axis=-1), 1., rtol=0., atol=1e-12)):
        raise ValueError('each history law requires normalized transition probabilities')


def _public_space(transitions, candidate, reference, initial):
    transitions, initial = np.asarray(transitions, dtype=float), np.asarray(initial, dtype=float)
    candidate, reference = np.asarray(candidate), np.asarray(reference)
    if (transitions.ndim != 4 or min(transitions.shape) < 1 or transitions.shape[1] != transitions.shape[-1]
            or initial.shape != (transitions.shape[1],)):
        raise ValueError('use compatible time, state, action, and reset spaces')
    for policy in (candidate, reference):
        if (policy.shape != transitions.shape[:2] or policy.dtype.kind not in 'iu'
                or np.any(policy < 0) or np.any(policy >= transitions.shape[2])):
            raise ValueError('each frozen policy needs one legal command at every public state and time')
    _check_law(transitions)
    _check_law(initial)
    return transitions, candidate, reference, initial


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
    transitions, candidate, reference, initial = _public_space(nominal[0], candidate, reference, initial)
    rewards = np.asarray(nominal[1], dtype=float)
    alternate, other_rewards = (np.asarray(item, dtype=float) for item in comparison)
    if (transitions.shape != alternate.shape or rewards.shape != transitions.shape[:-1] or other_rewards.shape != rewards.shape
            or not all(np.all(np.isfinite(item)) for item in (rewards, other_rewards))):
        raise ValueError('use two models with shared decision, state, and action spaces')
    _check_law(alternate)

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


def _worst_expectation(probabilities, values, radius):
    """Move available probability from the highest-valued states to the minimum."""
    lowest = int(np.argmin(values))
    remaining = min(radius, 1. - probabilities[lowest])
    expectation = probabilities @ values
    for index in np.argsort(values)[::-1]:
        if remaining <= 0. or values[index] == values[lowest]:
            break
        amount = min(remaining, probabilities[index])
        expectation -= amount * (values[index] - values[lowest])
        remaining -= amount
    return expectation


def gain_interval(transitions, radii, candidate, reference, initial, disagreement):
    """Propagate audited continuation contrasts through uncertain common prefixes.

    A transition radius bounds total variation in a shared decision row.
    Disagreement intervals bound the complete candidate-relative continuation
    at each first disagreement. The returned interval is conditional on joint
    coverage of those two inputs and a common reset law.
    """
    transitions, candidate, reference, initial = _public_space(transitions, candidate, reference, initial)
    radii, disagreement = (np.asarray(x, dtype=float) for x in (radii, disagreement))
    if (radii.shape != transitions.shape[:-1] or disagreement.shape != (*candidate.shape, 2) or not np.all(np.isfinite(disagreement))
            or not np.all(disagreement[..., 0] <= disagreement[..., 1]) or not np.all((0. <= radii) & (radii <= 1.))):
        raise ValueError('provide shared decision spaces, local radii, and ordered continuation intervals')

    following = np.zeros((len(initial), 2))
    for time in range(len(candidate) - 1, -1, -1):
        current = disagreement[time].copy()
        for state in np.flatnonzero(candidate[time] == reference[time]):
            action = candidate[time, state]
            probs, radius = transitions[time, state, action], radii[time, state, action]
            current[state, 0] = _worst_expectation(probs, following[:, 0], radius)
            current[state, 1] = -_worst_expectation(probs, -following[:, 1], radius)
        following = current
    return tuple((initial @ following).tolist())
