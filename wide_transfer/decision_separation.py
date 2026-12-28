"""Quantify common policy gain and necessary evidence across finite alternatives."""

from dataclasses import dataclass
from itertools import combinations

import numpy as np
from scipy.optimize import linprog
from scipy.sparse import block_diag, csr_matrix, eye, hstack, kron, vstack


@dataclass(frozen=True)
class Alternatives:
    """Rows are worlds, columns are policies chosen at deployment."""

    gain: np.ndarray
    harm: np.ndarray
    exposure: np.ndarray
    oracle_gain: np.ndarray

    def __post_init__(self):
        gain, harm, exposure, oracle = (np.asarray(field, dtype=float) for field in
                                        (self.gain, self.harm, self.exposure, self.oracle_gain))
        if (gain.ndim != 2 or min(gain.shape) == 0 or harm.shape != gain.shape or exposure.shape != gain.shape
                or oracle.shape != (len(gain),)):
            raise ValueError("provide aligned world-by-policy tables and one oracle gain per world")
        if any(not np.isfinite(field).all() for field in (gain, harm, exposure, oracle)):
            raise ValueError("the decision tables must be finite")
        if (np.any((harm < 0) | (harm > 1)) or np.any((exposure < 0) | (exposure > 1)) or np.any(oracle < 0)):
            raise ValueError("risk and exposure must be probabilities and oracle gains must be nonnegative")
        for name, value in (("gain", gain), ("harm", harm), ("exposure", exposure), ("oracle_gain", oracle)):
            object.__setattr__(self, name, value)

    def constraints(self, risk, conditional):
        if not 0 <= risk <= 1:
            raise ValueError("the harm limit must be a probability")
        harm_rows = (self.harm, self.harm - risk * self.exposure) if conditional else (self.harm,)
        rows = np.vstack((*harm_rows, -self.gain))
        return rows, np.r_[np.full(len(self.gain), risk), np.zeros(len(rows) - len(self.gain))]

    def excluded_releases(self, risk, conditional):
        """Identify releases that cannot be offset by another policy in the same world."""
        if not conditional:
            return np.zeros_like(self.harm, dtype=bool)
        surplus = self.harm - risk * self.exposure
        return (surplus > 0) & np.all(surplus >= 0, axis=1, keepdims=True)


def common_frontier(alternatives, risk=.05, *, conditional=True):
    """Maximize the common oracle fraction when protected evidence leaves the listed worlds possible."""
    rows, limit = alternatives.constraints(risk, conditional)
    worlds, policies = alternatives.gain.shape
    fractions = np.r_[np.zeros(len(rows) - worlds), alternatives.oracle_gain]
    answer = linprog(np.r_[np.zeros(policies), -1.], A_ub=np.c_[rows, fractions], b_ub=limit,
                     A_eq=[np.r_[np.ones(policies), 0.]], b_eq=[1.], bounds=(0., 1.), method="highs")
    if answer.status == 2:
        return None
    if not answer.success:
        raise ValueError(f"could not solve the common decision frontier: {answer.message}")
    return float(answer.x[-1]), answer.x[:-1]


def probability_matrix(likelihood, worlds):
    """Validate a world-by-outcome probability table."""
    likelihood = np.asarray(likelihood, dtype=float)
    if (likelihood.ndim != 2 or likelihood.shape[0] != worlds or likelihood.shape[1] == 0
            or not np.isfinite(likelihood).all() or np.any(likelihood < 0)
            or not np.allclose(likelihood.sum(axis=1), 1., rtol=0, atol=1e-12)):
        raise ValueError("provide one probability distribution over a common outcome alphabet per world")
    return likelihood


def history_frontier(alternatives, likelihood, risk=.05, *, conditional=True):
    """Find the best safe decision rule for given finite protected-history laws."""
    worlds, policies = alternatives.gain.shape
    likelihood = probability_matrix(likelihood, worlds)
    histories = likelihood.shape[1]
    rows, limit = alternatives.constraints(risk, conditional)
    associated_worlds = np.arange(len(rows)) % worlds
    coefficients = (likelihood[associated_worlds, :, None] * rows[:, None, :]).reshape(len(rows), -1)
    target = np.r_[np.zeros(len(rows) - worlds), alternatives.oracle_gain]
    inequalities = hstack((csr_matrix(coefficients), csr_matrix(target[:, None])), format="csr")
    totals = kron(eye(histories), np.ones((1, policies)), format="csr")
    equality = hstack((totals, csr_matrix((histories, 1))), format="csr")
    cost = np.r_[np.zeros(histories * policies), -1.]
    excluded = ((likelihood.T > 0).astype(int) @ alternatives.excluded_releases(risk, conditional)) > 0
    bounds = [(0., float(not blocked)) for blocked in excluded.ravel()] + [(0., 1.)]
    answer = linprog(cost, A_ub=inequalities, b_ub=limit, A_eq=equality,
                     b_eq=np.ones(histories), bounds=bounds, method="highs")
    if answer.status == 2:
        return None
    if not answer.success:
        raise ValueError(f"could not solve the finite protected-history frontier: {answer.message}")
    return float(answer.x[-1]), answer.x[:-1].reshape(histories, policies)


def fixed_schedule_frontier(alternatives, likelihoods, risk=.05, *, conditional=True, return_design=False):
    """Allow a lottery over protected probe schedules chosen before the first observation.

    With return_design=True, also return schedule probabilities and the conditional
    release table for each schedule. A zero-weight schedule has an arbitrary
    normalized retreat row: it will never be sampled.
    """
    worlds, policies = alternatives.gain.shape
    tables = tuple(probability_matrix(law, worlds) for law in likelihoods)
    if not tables:
        raise ValueError("the fixed comparison requires at least one probe schedule")
    joint = np.concatenate(tables, axis=1)
    histories, schedules = joint.shape[1], len(tables)
    source = np.repeat(np.arange(schedules), [table.shape[1] for table in tables])
    belong = csr_matrix((np.ones(histories), (np.arange(histories), source)), shape=(histories, schedules))
    rows, limit = alternatives.constraints(risk, conditional)
    world_index = np.arange(len(rows)) % worlds
    coefficients = (joint[world_index, :, None] * rows[:, None, :]).reshape(len(rows), -1)
    target = np.r_[np.zeros(len(rows) - worlds), alternatives.oracle_gain]
    inequalities = hstack((csr_matrix(coefficients), csr_matrix((len(rows), schedules)), csr_matrix(target[:, None])), format="csr")
    totals = kron(eye(histories), np.ones((1, policies)), format="csr")
    conservation = hstack((totals, -belong, csr_matrix((histories, 1))), format="csr")
    schedule_mass = csr_matrix(np.r_[np.zeros(histories * policies), np.ones(schedules), 0.][None, :])
    equality = vstack((conservation, schedule_mass), format="csr")
    excluded = (joint.T > 0) @ alternatives.excluded_releases(risk, conditional)
    bounds = [(0., float(not blocked)) for blocked in excluded.ravel()] + [(0., 1.)] * (schedules + 1)
    score = np.r_[np.zeros(histories * policies + schedules), -1.]
    answer = linprog(score, A_ub=inequalities, b_ub=limit, A_eq=equality,
                     b_eq=np.r_[np.zeros(histories), 1.], bounds=bounds, method="highs")
    if answer.status == 2:
        return None
    if not answer.success:
        raise ValueError(f"could not solve the randomized fixed probe frontier: {answer.message}")
    value = float(answer.x[-1])
    if not return_design:
        return value
    mass = np.maximum(answer.x[histories * policies:-1], 0.)
    if not np.isclose(mass.sum(), 1., atol=1e-8, rtol=0.):
        raise ValueError("schedule lottery is not normalized")
    mass /= mass.sum()
    joint_release = np.maximum(answer.x[:histories * policies].reshape(histories, policies), 0.)
    rules = []
    at = 0
    for j, table in enumerate(tables):
        rows_j = joint_release[at:at + table.shape[1]].copy()
        at += table.shape[1]
        if mass[j] <= 0.:
            rows_j[:] = 0.; rows_j[:, 0] = 1.
        else:
            totals_j = rows_j.sum(axis=1, keepdims=True)
            if np.any(totals_j <= 0.) or not np.allclose(totals_j, mass[j], rtol=1e-6, atol=1e-8):
                raise ValueError("schedule release table violates mass conservation")
            rows_j /= totals_j
        rules.append(rows_j)
    return value, mass, tuple(rules)


def pair_separation(alternatives, target, risk=.05, *, conditional=True):
    """Bound the total variation needed to reach the two worlds' acceptable decisions."""
    if len(alternatives.gain) != 2 or not 0 <= target <= 1:
        raise ValueError("compare two worlds at a gain fraction between zero and one")
    rows, limit = alternatives.constraints(risk, conditional)
    policies = alternatives.gain.shape[1]
    bounds = limit.copy()
    bounds[-2:] -= target * alternatives.oracle_gain
    constraints = np.zeros((len(rows) + 2 * policies, 3 * policies))
    for world in (0, 1):
        columns = slice(world * policies, (world + 1) * policies)
        constraints[world:len(rows):2, columns] = rows[world::2]
    unit = np.eye(policies)
    constraints[len(rows):] = np.vstack((np.hstack((unit, -unit, -unit)), np.hstack((-unit, unit, -unit))))
    totals = np.zeros((2, 3 * policies))
    totals[0, :policies] = totals[1, policies:2 * policies] = 1.
    answer = linprog(np.r_[np.zeros(2 * policies), np.full(policies, .5)], A_ub=constraints,
                     b_ub=np.r_[bounds, np.zeros(2 * policies)], A_eq=totals, b_eq=[1., 1.],
                     bounds=(0., 1.), method="highs")
    if answer.status == 2:
        return None
    if not answer.success:
        raise ValueError(f"could not solve the decisions' required separation: {answer.message}")
    return float(answer.fun)


def joint_separation(alternatives, target, risk=.05, *, conditional=True, prior=None):
    """Minimize the TV between joint world-policy draws and their independent marginals."""
    if not 0 <= target <= 1:
        raise ValueError("the target oracle fraction must lie between zero and one")
    worlds, policies = alternatives.gain.shape
    weights = np.full(worlds, 1 / worlds) if prior is None else np.asarray(prior, dtype=float)
    if weights.shape != (worlds,) or not np.isfinite(weights).all() or np.any(weights <= 0):
        raise ValueError("provide a strictly positive weight for every world")
    weights = weights / weights.max()
    weights /= weights.sum()

    rows, bounds = alternatives.constraints(risk, conditional)
    bounds[-worlds:] -= target * alternatives.oracle_gain
    per_world = block_diag([rows[world::worlds] for world in range(worlds)], format="csr")
    dimension = worlds * policies
    unit = eye(dimension, format="csr")
    mixture = kron(np.eye(worlds) - weights[None, :], eye(policies), format="csr")
    distances = vstack((hstack((mixture, -unit)), hstack((-mixture, -unit))), format="csr")
    inequalities = vstack((hstack((per_world, csr_matrix((len(rows), dimension)))), distances), format="csr")
    totals = kron(eye(worlds), np.ones((1, policies)), format="csr")
    equality = hstack((totals, csr_matrix((worlds, dimension))), format="csr")
    cost = np.r_[np.zeros(dimension), np.repeat(weights, policies) / 2]
    answer = linprog(cost, A_ub=inequalities, b_ub=np.r_[bounds.reshape(-1, worlds).T.ravel(), np.zeros(2 * dimension)],
                     A_eq=equality, b_eq=np.ones(worlds), bounds=(0., 1.), method="highs")
    if answer.status == 2:
        return None
    if not answer.success:
        raise ValueError(f"could not solve the joint decision separation: {answer.message}")
    return float(answer.fun)
