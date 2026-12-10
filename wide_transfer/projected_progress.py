"""Learn monotone goal coordinates from differences in the public history."""

from dataclasses import dataclass

import numpy as np
from scipy.optimize import minimize

from wide_transfer.delayed_progress import balanced_error


EPSILON = 1e-8
MIN_WRITES = 8
MAX_FIELDS = 4
PROJECTION_PENALTY = 128.
MAX_BACKWARD_RATIO = .10


@dataclass(frozen=True)
class Coordinates:
    center: np.ndarray
    axes: np.ndarray

    def encode(self, frames):
        return (frames - self.center) @ self.axes

    def restore(self, encoded):
        return self.center + encoded @ self.axes.T


def canonical_coordinates(traces):
    """Fix signs and order using the same archived contrasts after an orthogonal change."""
    observations = np.concatenate([trace.frames for trace in traces])
    center = observations[0].copy()
    directions = (observations - center).copy()
    bound = max(1., np.linalg.norm(directions, axis=1).max()) * EPSILON
    axes = []
    for _ in range(observations.shape[1]):
        length = np.linalg.norm(directions, axis=1)
        size = length.max()
        if size <= bound:
            break
        pivot = int(np.flatnonzero(length >= size - bound)[0])
        axis = directions[pivot] / length[pivot]
        axes.append(axis)
        directions -= np.outer(directions @ axis, axis)
    return Coordinates(center, np.stack(axes, axis=1)) if axes else None


def live_contrasts(traces):
    ages = []
    for age in range(max(len(trace.commands) for trace in traces)):
        frames = np.asarray([trace.frames[age] for trace in traces if age < len(trace.commands)])
        if len(frames) > 1:
            ages.append(frames - frames.mean(axis=0))
    width = traces[0].frames.shape[1]
    return np.concatenate(ages) if ages else np.empty((0, width))


def whitening(traces):
    contrasts = live_contrasts(traces)
    if not len(contrasts):
        return None
    values, axes = np.linalg.eigh(contrasts.T @ contrasts / len(contrasts))
    measured = values > max(EPSILON ** 2, EPSILON * values[-1])
    if not measured.any():
        return None
    origin = np.concatenate([trace.frames[:-1] for trace in traces]).mean(axis=0)
    return Coordinates(origin, axes[:, measured] / np.sqrt(values[measured]))


def project(direction, changes):
    penalty = PROJECTION_PENALTY / len(changes)

    def objective(vector):
        backwards = np.minimum(changes @ vector, 0.)
        change = vector - direction
        loss = .5 * (change @ change + penalty * (backwards @ backwards))
        return loss, change + penalty * changes.T @ backwards

    fit = minimize(objective, direction, jac=True, method="L-BFGS-B", options={"gtol": 1e-9, "maxiter": 250})
    magnitude = np.linalg.norm(fit.x)
    return fit.x / magnitude if fit.success and magnitude > EPSILON else None


def changes_in(traces, coordinates):
    return np.concatenate([np.diff(coordinates.encode(trace.frames[:-1]), axis=0) for trace in traces])


def persistent(projected):
    forward = np.maximum(projected, 0.)
    backward = np.maximum(-projected, 0.)
    return ((forward > EPSILON).sum(axis=0) >= MIN_WRITES) & (backward.sum(axis=0) <= MAX_BACKWARD_RATIO * forward.sum(axis=0))


@dataclass(frozen=True)
class ProjectedGoal:
    coordinates: Coordinates
    directions: np.ndarray
    start: np.ndarray
    threshold: np.ndarray

    @property
    def fields(self):
        return tuple(range(len(self.start)))

    def levels(self, frames):
        value = self.coordinates.encode(frames) @ self.directions
        return np.clip((value - self.start) / (self.threshold - self.start), 0., 1.)

    def reached(self, frames):
        return np.all(self.levels(frames) >= 1 - EPSILON, axis=-1)


def fit_goal(discovery, validation):
    if min(len(discovery), len(validation)) < MIN_WRITES:
        return None, None
    positive = np.asarray([trace.gain > .05 for trace in discovery])
    if not positive.any() or positive.all():
        return None, None
    coordinates = whitening(discovery)
    if coordinates is None:
        return None, None
    changes = changes_in(discovery, coordinates)
    if not len(changes):
        return None, None
    terminal = coordinates.encode(np.stack([trace.frames[-1] for trace in discovery]))
    starts = coordinates.encode(np.stack([trace.frames[0] for trace in discovery]))
    success = terminal[positive].mean(axis=0)
    failures = terminal[~positive]
    near = np.argsort(np.square(failures - success).sum(axis=1), kind="stable")[:32]
    seeds = np.vstack((success - failures.mean(axis=0), success - failures[near]))
    vectors = []
    for seed in seeds:
        vector = project(seed, changes)
        if vector is not None and persistent(changes @ vector) and not any(old @ vector > .995 for old in vectors):
            vectors.append(vector)
    if not vectors:
        return None, None
    axes = np.stack(vectors, axis=1)
    initial = np.quantile(starts @ axes, .90, axis=0)
    values = terminal @ axes
    thresholds = values[positive].min(axis=0) - EPSILON
    eligible = thresholds > initial + EPSILON
    rejected = values < thresholds
    left, chosen = ~positive, []
    for _ in range(MAX_FIELDS):
        covers = (left[:, None] & rejected).sum(axis=0) * eligible
        field = int(covers.argmax())
        if not covers[field]:
            break
        chosen.append(field)
        left &= ~rejected[:, field]
    if not chosen:
        return None, None
    goal = ProjectedGoal(coordinates, axes[:, chosen], initial[chosen], thresholds[chosen])
    actual = goal.reached(np.stack([trace.frames[-1] for trace in validation]))
    expected = np.asarray([trace.gain > .05 for trace in validation])
    error = float(balanced_error(expected, actual))
    supported = persistent(changes_in(validation, coordinates) @ goal.directions).all()
    return (goal if supported and error <= .10 else None), error
