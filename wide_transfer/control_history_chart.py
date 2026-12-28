"""Check an observation-history motion model with the previous command retained."""

from dataclasses import dataclass

import numpy as np

from wide_transfer import event_motion_observer as existing
from wide_transfer import event_segmented_feedback as events
from wide_transfer import packed_motion_recoding as packing


@dataclass(frozen=True)
class Chart:
    axis: existing.Axis
    location: float
    scale: float
    position: float
    lag: float
    immediate: tuple
    delayed: tuple

    def reading(self, words):
        positions = (self.axis.encoding.decode(words) - self.axis.residue) / self.axis.step
        return (positions - self.location) / self.scale

    def error(self, sample):
        observations, actions = sample
        points = self.reading(observations)
        previous, current = points[:, 0], points[:, 1]
        direct, delay = np.asarray(self.immediate), np.asarray(self.delayed)
        initial = current
        old = actions[:, 0]
        for command in actions[:, 1:].T:
            prediction = self.position * current + self.lag * previous + direct[command] + delay[old]
            previous, current, old = current, prediction, command
        target = points[:, 2]
        residual = np.square(current - target).mean()
        persistence = np.square(initial - target).mean()
        return float(residual / max(persistence, 1e-9))


def samples(segments, plan, commands, horizon):
    index = {command: number for number, command in enumerate(commands)}
    landmarks = {*plan.cues, plan.settled}
    values, actions = [], []
    for words, issued in segments:
        for age in range(1, len(words) - horizon):
            if not landmarks.isdisjoint(words[age - 1:age + horizon + 1]):
                continue
            order = issued[age - 1:age + horizon]
            if len(order) != horizon + 1 or any(command not in index for command in order):
                continue
            values.append((words[age - 1], words[age], words[age + horizon]))
            actions.append(tuple(index[command] for command in order))
    return np.asarray(values, dtype=np.int64), np.asarray(actions, dtype=np.int64)


def axes(lookups, plan):
    encodings = packing.candidates(lookups, plan.cues, plan.settled)
    readings = np.unique(np.concatenate(tuple(block[1][0] for block in lookups)))
    for encoding in encodings:
        possible = np.unique(encoding.decode(readings))
        step = int(np.gcd.reduce(np.diff(possible))) if len(possible) >= 5 else 0
        if 3 <= step <= 160:
            yield existing.Axis(encoding, step, int(possible[0] % step))


def estimate(axis, readings, commands, previous_action):
    words, actions = readings
    decoded = (axis.encoding.decode(words) - axis.residue) / axis.step
    center, scale = np.median(decoded[:, 1]), np.std(decoded[:, 1])
    if scale < 1e-8:
        return None
    previous, current, future = ((decoded - center) / scale).T
    actions_before, actions_now = actions.T
    indicators = np.eye(len(commands))
    predictors = np.column_stack((current, previous, indicators[actions_now]))
    if previous_action:
        predictors = np.column_stack((predictors, indicators[actions_before, 1:]))
    fitted, _, rank, _ = np.linalg.lstsq(predictors, future, rcond=None)
    if rank < predictors.shape[1]:
        return None
    direct, lag = fitted[2:len(commands) + 2], fitted[len(commands) + 2:]
    delayed = (0., *lag.tolist()) if previous_action else (0.,) * len(commands)
    return Chart(axis, float(center), float(scale), float(fitted[0]), float(fitted[1]), tuple(direct.tolist()), delayed)


def partitions(plan, histories, commands):
    return tuple({horizon: samples(parts, plan, commands, horizon) for horizon in (1, 8)}
                 for index in range(3)
                 for parts in (tuple(part for episode in events.segments(histories[index::3], plan.cues)
                                     for part in episode),))


def models(plan, histories, commands, *, previous_action):
    folds = partitions(plan, histories, commands)
    if min(len(fold[8][0]) for fold in folds) < 32:
        return None, None
    search = [{1: (fold[1][0].ravel(), None, fold[1][0].ravel())} for fold in folds[:2]]
    candidates = []
    for axis in axes(search, plan):
        estimates = [estimate(axis, fold[1], commands, previous_action) for fold in folds[:2]]
        if all(estimates):
            score = max(estimate.error(fold[8]) for estimate, fold in zip(estimates, folds[1::-1], strict=True))
            candidates.append((score, axis.encoding.modulus, axis))
    if not candidates:
        return None, None
    axis = min(candidates, key=lambda result: result[:2])[-1]
    joined = tuple(np.concatenate((folds[0][1][i], folds[1][1][i])) for i in range(2))
    chart = estimate(axis, joined, commands, previous_action)
    return (chart, chart.error(folds[2][8])) if chart is not None else (None, None)
