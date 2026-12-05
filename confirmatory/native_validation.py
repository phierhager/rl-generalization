"""Audit-validated native-coordinate survival forecasts for frozen policies."""

from dataclasses import dataclass

import numpy as np


def design(states, actions, location, scale, action_limit):
    normalized = (states - location) / scale
    return np.column_stack((np.ones(len(states)), normalized, actions / action_limit))


def terminal_rule(next_states, terminated):
    failure_count = np.count_nonzero(terminated)
    survival_count = len(terminated) - failure_count
    if not failure_count or not survival_count:
        return None
    best = None
    for axis in range(next_states.shape[1]):
        magnitudes = np.abs(next_states[:, axis])
        order = np.argsort(magnitudes, kind="stable")
        truth = terminated[order]
        values = magnitudes[order]
        thresholds = np.flatnonzero(np.diff(values) > 0)
        if not len(thresholds):
            continue
        errors = 1.0 + np.cumsum(np.where(truth, 1 / failure_count, -1 / survival_count))
        split = thresholds[errors[thresholds].argmin()]
        estimate = errors[split], axis, float((values[split] + values[split + 1]) / 2)
        if best is None or estimate < best:
            best = estimate
    if best is None:
        return None
    _, axis, threshold = best
    return axis, threshold


@dataclass(frozen=True)
class NativeSurvival:
    initial: np.ndarray
    location: np.ndarray
    scale: np.ndarray
    action_limit: float
    dynamics: np.ndarray
    axis: int
    threshold: float
    live_reward: float
    terminal_reward: float
    audit_error: float

    def gains(self, tables, encoding):
        policies, horizon, _ = tables.shape
        state = np.broadcast_to(self.initial, (policies, *self.initial.shape)).copy()
        active = np.ones(state.shape[:2], dtype=bool)
        rewards = np.zeros(active.shape)
        indexes = np.arange(policies)[:, None]
        for time in range(horizon):
            if not active.any():
                break
            cell = encoding.states(state)
            controls = encoding.actions[tables[indexes, time, cell]]
            before = state.reshape(-1, self.initial.shape[1])
            data = design(before, controls.ravel(), self.location, self.scale, self.action_limit)
            change = np.clip(data @ self.dynamics, -10.0, 10.0) * self.scale
            state = np.clip((before + change).reshape(state.shape), -100.0, 100.0)
            termination = np.abs(state[..., self.axis]) > self.threshold
            rewards += active * np.where(termination, self.terminal_reward, self.live_reward)
            active &= ~termination
        returns = rewards.mean(axis=1) / horizon
        return returns - returns[0]


def audited_native_model(fitting, audit, initial, action_limit):
    """Use native survival prediction when an independently audited threshold fits the logs."""
    fitting = fitting.select(~fitting.source)
    audit = audit.select(~audit.source)
    if np.count_nonzero(audit.terminated) < 4 or np.count_nonzero(~audit.terminated) < 4:
        return None
    rule = terminal_rule(fitting.successors, fitting.terminated)
    if rule is None:
        return None
    axis, threshold = rule
    predicted = np.abs(audit.successors[:, axis]) > threshold
    audit_error = (np.mean(~predicted[audit.terminated]) + np.mean(predicted[~audit.terminated])) / 2
    live = fitting.rewards[~fitting.terminated]
    terminal = fitting.rewards[fitting.terminated]
    if audit_error > 0.05 or np.std(live) > 0.02 or np.std(terminal) > 0.02:
        return None
    location = fitting.states.mean(axis=0)
    scale = np.maximum(0.01, fitting.states.std(axis=0))
    inputs = design(fitting.states, fitting.actions, location, scale, action_limit)
    target = (fitting.successors - fitting.states) / scale
    gram = inputs.T @ inputs + 0.04 * np.eye(inputs.shape[1])
    dynamics = np.linalg.solve(gram, inputs.T @ target)
    return NativeSurvival(initial, location, scale, action_limit, dynamics, axis, threshold,
                          float(live.mean()), float(terminal.mean()), float(audit_error))
