"""Align independently fit motion charts by their controlled impulse responses."""

from dataclasses import dataclass

import numpy as np


FIT_HORIZONS = (0, 1, 3)
CHECK_HORIZONS = (2, 4, 6, 8)


@dataclass(frozen=True)
class Alignment:
    transform: tuple
    offset: tuple
    condition: float
    fit_error: float
    check_error: float
    transition_error: float

    @property
    def supported(self):
        return self.condition <= 20. and max(self.fit_error, self.check_error, self.transition_error) <= .20

    def move(self, observed):
        return np.asarray(observed) @ np.asarray(self.transform) + self.offset


def response(drift, impulses, horizons):
    return np.concatenate(tuple(impulses @ np.linalg.matrix_power(drift, horizon) for horizon in horizons))


def discrepancy(predicted, actual):
    return float(np.linalg.norm(predicted - actual) / max(np.linalg.norm(actual), 1e-9))


def align(earlier, current):
    source, target = np.asarray(earlier[4]), np.asarray(current[4])
    old_actions, new_actions = earlier[5], current[5]
    if set(old_actions) != set(new_actions):
        return None
    old_drift, new_drift = source[:2], target[:2]
    old_offsets = source[2:]
    new_offsets = target[2:][[new_actions.index(action) for action in old_actions]]
    old_impulses = old_offsets - old_offsets.mean(axis=0)
    new_impulses = new_offsets - new_offsets.mean(axis=0)
    observed = response(old_drift, old_impulses, FIT_HORIZONS)
    desired = response(new_drift, new_impulses, FIT_HORIZONS)
    bases, _, rank, singular = np.linalg.lstsq(observed, desired, rcond=None)
    if rank != 2 or np.linalg.matrix_rank(bases) != 2:
        return None
    equation = np.eye(2) - new_drift
    if np.linalg.norm(equation, ord=2) <= .02 or np.linalg.cond(equation) > 30.:
        return None
    offset = np.linalg.solve(equation.T, (new_offsets - old_offsets @ bases).mean(axis=0))
    check_old = response(old_drift, old_impulses, CHECK_HORIZONS)
    check_new = response(new_drift, new_impulses, CHECK_HORIZONS)
    return Alignment(tuple(map(tuple, bases.tolist())), tuple(offset.tolist()), float(singular[0] / singular[-1]),
                     discrepancy(observed @ bases, desired), discrepancy(check_old @ bases, check_new),
                     discrepancy(old_drift @ bases, bases @ new_drift))
