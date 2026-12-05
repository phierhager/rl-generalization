"""Paired counterfactual error budgets computed entirely from offline data."""

from dataclasses import dataclass

import numpy as np

from .benchmarks import random_stream
from .learner import Fit, Model, expected_returns
from .native_validation import NativeSurvival


def split_audit(log, family, seed):
    """Reserve complete trajectories for auditing model discrepancies."""
    audited = np.zeros(len(log.episodes), dtype=bool)
    for source in (False, True):
        eligible = np.unique(log.episodes[log.source == source])
        if len(eligible) < 2:
            continue
        rng = random_stream(family, seed, source, "certificate-audit")
        count = max(1, len(eligible) // 4)
        audited |= np.isin(log.episodes, rng.permutation(eligible)[:count])
    return log.select(~audited), log.select(audited)


def paired_derivatives(model, tables, terminal, initial):
    """Differentiate normalized gain against the same reward and kernel for both policies."""
    policies, horizon, n_states = tables.shape
    n_actions = model.rewards.shape[1]
    states = np.arange(n_states)[None, :]
    batch = np.arange(policies)[:, None]
    values = np.empty((horizon + 1, policies, n_states))
    values[-1] = terminal
    for time in reversed(range(horizon)):
        actions = tables[:, time]
        values[time] = model.rewards[states, actions] / horizon + np.einsum(
            "bsj,bj->bs", model.transitions[states, actions], values[time + 1]
        )
    occupancy = np.broadcast_to(initial, (policies, n_states)).copy()
    rewards = np.zeros((policies, n_states, n_actions))
    transitions = np.zeros((policies, n_states, n_actions, n_states))
    for time in range(horizon):
        actions = tables[:, time]
        rewards[batch, states, actions] += occupancy / horizon
        transitions[batch, states, actions] += occupancy[:, :, None] * values[time + 1, :, None, :]
        occupancy = np.einsum("bs,bsj->bj", occupancy, model.transitions[states, actions])
    points = values[0] @ initial
    return points[1:] - points[0], rewards[1:] - rewards[0], transitions[1:] - transitions[0]


@dataclass(frozen=True)
class Audit:
    reward_shift: np.ndarray
    transition_shift: np.ndarray
    reward_radius: np.ndarray
    transition_radius: np.ndarray


def audit_rows(fit, log):
    """Estimate prototype-level discrepancy and unresolved error from held-out log episodes."""
    shape = fit.nominal.rewards.shape
    n_states, n_actions = shape
    encoding = fit.encoding
    states = encoding.states(log.states)
    actions = encoding.action_ids(log.actions)
    successors = np.where(log.terminated, n_states - 1, encoding.states(log.successors))
    weight = np.where(log.source, 0.25, 1.0)
    counts = np.zeros(shape)
    rewards = np.zeros(shape)
    reward_squares = np.zeros(shape)
    transitions = np.zeros((*shape, n_states))
    np.add.at(counts, (states, actions), weight)
    np.add.at(rewards, (states, actions), weight * log.rewards)
    np.add.at(reward_squares, (states, actions), weight * log.rewards ** 2)
    np.add.at(transitions, (states, actions, successors), weight)
    episodes = np.zeros(shape)
    if len(states):
        groups, first = np.unique(np.column_stack((log.episodes, states, actions)), axis=0, return_index=True)
        np.add.at(episodes, (groups[:, 1], groups[:, 2]), weight[first])
    nonempty = counts > 0
    mean_reward = np.divide(rewards, counts, out=fit.nominal.rewards.copy(), where=nonempty)
    mean_transition = np.divide(transitions, counts[..., None], out=fit.nominal.transitions.copy(),
                                where=nonempty[..., None])
    mean_square = np.divide(reward_squares, counts, out=mean_reward ** 2, where=nonempty)
    shrink = episodes / (episodes + 4.0)
    reward_shift = shrink * (mean_reward - fit.nominal.rewards)
    transition_shift = shrink[..., None] * (mean_transition - fit.nominal.transitions)
    reward_radius = np.minimum(1.0, np.sqrt(np.maximum(0.0, mean_square - mean_reward ** 2) / (episodes + 1.0))
                               + 1.0 / (episodes + 1.0))
    transition_radius = np.minimum(1.0, np.sqrt(2.0 / (episodes + 1.0)))
    reward_radius[-1] = 0.0
    transition_radius[-1] = 0.0
    return Audit(reward_shift, transition_shift, reward_radius, transition_radius)


def projection(reward_weights, transition_weights, reward_shift, transition_shift):
    return np.einsum("bsa,sa->b", reward_weights, reward_shift) + np.einsum(
        "bsaj,saj->b", transition_weights, transition_shift
    )


@dataclass(frozen=True)
class ErrorBudget:
    fit: Fit
    audit: Audit | None
    center_audit: bool = False
    native: NativeSurvival | None = None

    def score(self, tables, baseline):
        fit = self.fit
        policies = np.concatenate((baseline[None], tables))
        point, reward_weights, transition_weights = paired_derivatives(
            fit.nominal, policies, fit.terminal, fit.initial
        )
        cap = 1.0 + np.abs(point)
        first_order = np.zeros(len(tables))
        remainder = np.zeros(len(tables))
        finite_set_bound = cap.copy()
        center = point.copy()
        if fit.joint:
            model_returns = expected_returns(fit.joint, policies, fit.terminal, fit.initial)
            model_gains = model_returns[:, 1:] - model_returns[:, :1]
            errors = model_gains - point
            shifts = np.array([projection(reward_weights, transition_weights,
                                         model.rewards - fit.nominal.rewards,
                                         model.transitions - fit.nominal.transitions) for model in fit.joint])
            first_order = np.abs(shifts).max(axis=0)
            remainder = np.abs(errors - shifts).max(axis=0)
            finite_set_bound = np.minimum(cap, np.max(np.abs(shifts) + np.abs(errors - shifts), axis=0))
            if self.center_audit and self.audit is None:
                center = (model_gains.min(axis=0) + model_gains.max(axis=0)) / 2
        audit_bias = np.zeros(len(tables))
        unresolved = np.zeros(len(tables))
        if self.audit is not None:
            audit = self.audit
            audit_bias = projection(reward_weights, transition_weights, audit.reward_shift, audit.transition_shift)
            unresolved = np.einsum("bsa,sa->b", np.abs(reward_weights), audit.reward_radius) + np.einsum(
                "bsa,sa->b", np.ptp(transition_weights, axis=-1), audit.transition_radius
            )
            if self.center_audit:
                model = Model(fit.nominal.transitions + audit.transition_shift,
                              fit.nominal.rewards + audit.reward_shift)
                values = expected_returns((model,), policies, fit.terminal, fit.initial)[0]
                center = (point + values[1:] - values[0]) / 2
        combined = np.minimum(cap, np.maximum(finite_set_bound, np.abs(audit_bias) + unresolved))
        scores = [dict(error_budget=float(bound), coherent_budget=float(coherent), projection_max=float(linear),
                       remainder_max=float(nonlinear), audit_bias=float(bias), audit_unresolved=float(unknown),
                       standardized_margin=float(gain / max(bound, 1e-6)))
                  for gain, bound, coherent, linear, nonlinear, bias, unknown in zip(
                      point, combined, finite_set_bound, first_order, remainder, audit_bias, unresolved, strict=True
                  )]
        if self.center_audit:
            for score, adjusted in zip(scores, center, strict=True):
                score["audit_center_gain"] = float(adjusted)
        return scores
