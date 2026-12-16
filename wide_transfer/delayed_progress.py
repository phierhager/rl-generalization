"""Infer terminal progress and estimate action effects from randomized commands."""

from dataclasses import dataclass
from itertools import combinations

import numpy as np

from online_study.learning import Controller, Representation
from wide_transfer.action_geometry_development import ridge
from wide_transfer.learned_readout_memory_development import raw
from wide_transfer.public_readout_development import PublicVector


MIN_WRITES = 8
MAX_FIELDS = 4
EPSILON = 1e-9
LAGS = (1, 4, 8)


@dataclass(frozen=True)
class Trace:
    frames: np.ndarray
    commands: np.ndarray
    gain: float


def trajectories(trials, actions, floor):
    indices = {action: index for index, action in enumerate(actions)}
    for trial in trials:
        if not trial.trace or not trial.trace[-1][2].done:
            continue
        observations = [trial.observation, *(outcome.observation for _, _, outcome in trial.trace)]
        commands = [command for _, command, _ in trial.trace]
        if all(action in indices for action in commands) and all(isinstance(obs, PublicVector) for obs in observations):
            frames = np.stack([raw(observation) for observation in observations])
            if np.isfinite(frames).all():
                yield Trace(frames, np.array([indices[command] for command in commands]),
                            (trial.returned - floor) / (1 - floor))


def persistent_directions(traces):
    # Use live frames at the same decision age to exclude elapsed-time counters.
    width = traces[0].frames.shape[1]
    varies = np.zeros(width, dtype=bool)
    for age in range(max(len(trace.commands) for trace in traces)):
        live = [trace.frames[age] for trace in traces if age < len(trace.commands)]
        if len(live) > 1:
            varies |= np.ptp(live, axis=0) > EPSILON
    changes = np.concatenate([np.diff(trace.frames, axis=0) for trace in traces])
    early_changes = np.concatenate([np.diff(trace.frames[:-1], axis=0) for trace in traces])
    up = np.sum(changes > EPSILON, axis=0)
    down = np.sum(changes < -EPSILON, axis=0)
    early_writes = np.sum(np.abs(early_changes) > EPSILON, axis=0)
    monotone = (early_writes >= MIN_WRITES) & (np.maximum(up, down) >= .98 * (up + down))
    return np.where(varies & monotone, np.where(up >= down, 1, -1), 0)


@dataclass(frozen=True)
class Goal:
    fields: tuple
    directions: np.ndarray
    start: np.ndarray
    threshold: np.ndarray

    def levels(self, frames):
        gap = self.threshold - self.start
        return np.clip((frames[..., self.fields] * self.directions - self.start) / gap, 0., 1.)

    def reached(self, frames):
        return np.all(self.levels(frames) >= 1 - EPSILON, axis=-1)


def balanced_error(required, prediction):
    if not required.any() or required.all():
        return 1.
    return .5 * (np.mean(~prediction[required]) + np.mean(prediction[~required]))


def fit_goal(discovery, validation):
    if min(len(discovery), len(validation)) < MIN_WRITES:
        return None, None
    directions = persistent_directions(discovery)
    outcomes = np.stack([trace.frames[-1] for trace in discovery]) * directions
    positive = np.array([trace.gain > .05 for trace in discovery])
    if not positive.any() or positive.all():
        return None, None
    starts = np.quantile(np.stack([trace.frames[0] for trace in discovery]) * directions, .90, axis=0)
    # This is the highest threshold that all positive endpoints satisfy.
    thresholds = outcomes[positive].min(axis=0)
    options = np.flatnonzero((directions != 0) & (thresholds > starts + EPSILON))
    if not len(options):
        return None, None
    options = sorted(options, key=lambda field: (np.mean(outcomes[:, field] >= thresholds[field]), field))[:12]
    atoms = outcomes >= thresholds
    candidates = (fields for count in range(1, min(MAX_FIELDS, len(options)) + 1) for fields in combinations(options, count))
    fields = min(candidates, key=lambda group: (balanced_error(positive, atoms[:, group].all(axis=1)) + .02 * len(group), group))
    selected = list(fields)
    goal = Goal(fields, directions[selected], starts[selected], thresholds[selected])
    expected = np.array([trace.gain > .05 for trace in validation])
    actual = goal.reached(np.stack([trace.frames[-1] for trace in validation]))
    error = balanced_error(expected, actual)
    valid = error <= .10 and np.all(persistent_directions(validation)[selected] == goal.directions)
    return (goal if valid else None), float(error)


class Readout:
    def __init__(self, values):
        low, self.center, high = np.quantile(values, (.05, .5, .95), axis=0)
        self.scale = np.maximum(high - low, .2 * np.ptp(values, axis=0)).clip(min=EPSILON)
        self.left, self.right = np.triu_indices(len(self.center))

    def features(self, values):
        scaled = np.clip((values - self.center) / self.scale, -3, 3)
        products = scaled[..., self.left] * scaled[..., self.right]
        return np.concatenate((np.ones(scaled.shape[:-1] + (1,)), scaled, products), axis=-1)


def design_rows(archive, goal, horizon):
    frames, commands, fold, targets = [], [], [], []
    for episode, trace in enumerate(archive):
        age = np.arange(len(trace.commands))
        frames.append(np.column_stack((trace.frames[:-1], age / horizon)))
        commands.append(trace.commands)
        fold.extend([episode % 2] * len(age))
        payout = np.full((len(age), 1), trace.gain)
        if goal is None:
            targets.append(payout)
        else:
            levels = goal.levels(trace.frames)
            future = [levels[np.minimum(age + lag, len(age))] for lag in LAGS]
            targets.append(np.column_stack((payout, *future)))
    return np.concatenate(frames), np.concatenate(commands), np.asarray(fold), np.concatenate(targets)


@dataclass(frozen=True)
class Effects:
    readout: Readout
    baseline: np.ndarray
    offsets: np.ndarray
    supported: np.ndarray

    def predict(self, values):
        features = self.readout.features(values)
        return features @ self.baseline + features @ self.offsets


def response_models(archive, goal, horizon, actions):
    if len(archive) < MIN_WRITES:
        return (), ()
    frames, commands, fold, targets = design_rows(archive, goal, horizon)
    models, improvement = [], []
    for member in (0, 1):
        train, check = fold == member, fold != member
        readout = Readout(frames[train])
        features = readout.features(frames)
        baseline = ridge(features[train], targets[train], 8.)
        residual = targets - features @ baseline
        offsets, supported = [], []
        for command in range(actions):
            mask = train & (commands == command)
            supported.append(mask.sum() >= MIN_WRITES)
            offsets.append(ridge(features[mask], residual[mask], 16.) if supported[-1] else np.zeros_like(baseline))
        offsets = np.stack(offsets)
        offsets -= offsets.mean(axis=0)
        predicted = np.einsum("nd,ndy->ny", features[check], offsets[commands[check]])
        improvement.append(np.mean(residual[check] ** 2 - (residual[check] - predicted) ** 2, axis=0))
        models.append(Effects(readout, baseline, offsets, np.asarray(supported)))
    return models, np.min(np.stack(improvement), axis=0)


class ProgressPolicy(Controller):
    def __init__(self, models, actions, fallback, horizon, progress):
        super().__init__(Representation(), fallback)
        self.models, self.actions, self.horizon, self.progress = models, actions, horizon, progress
        self.supported = np.logical_and.reduce([model.supported for model in models])

    def action(self, context, remaining, abort=False):
        if abort or remaining <= 1 or not isinstance(context[0], PublicVector):
            return self.fallback
        observed = np.r_[raw(context[0]), (self.horizon - remaining) / self.horizon]
        predicted = np.stack([model.predict(observed) for model in self.models]).clip(0, 1)
        scores = predicted[..., 0]
        if self.progress:
            levels = np.stack(np.split(predicted[..., 1:], len(LAGS), axis=-1), axis=-2)
            chosen = levels[..., 0, :] if self.progress == "immediate" else levels[..., 1:, :].mean(axis=-2)
            utility = .5 * (chosen.min(axis=-1) + chosen.mean(axis=-1))
            scores = .5 * (scores + utility)
        conservative = np.where(self.supported, scores.min(axis=0), -np.inf)
        choice = int(conservative.argmax())
        return self.actions[choice] if conservative[choice] > 0 else self.fallback
