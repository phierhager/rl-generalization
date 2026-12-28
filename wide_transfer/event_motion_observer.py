"""Recover a decision state from successive readings when one motion field disappears."""

from dataclasses import astuple, dataclass

import numpy as np

from wide_transfer import cyclic_motion as periods
from wide_transfer import evidence_selected_control as discovery
from wide_transfer import event_segmented_feedback as events
from wide_transfer import packed_motion_recoding as packing
from wide_transfer import trailer_coordinate_development as coordinate


TAG = 'compiled_position_history_feedback'


@dataclass(frozen=True)
class Axis:
    encoding: packing.Affine
    step: int
    residue: int

    def state(self, words):
        position = (self.encoding.decode(words) - self.residue) / self.step
        return np.stack((position[..., 1], position[..., 1] - position[..., 0]), axis=-1)


class Positions:
    def decode(self, points):
        return points


def windows(paths, plan, commands, length):
    before, chosen, after = [], [], []
    symbols = {*plan.cues, plan.settled}
    index = {command: order for order, command in enumerate(commands)}
    for observations, actions in paths:
        for age in range(1, len(observations) - length):
            words = observations[age - 1:age + length + 1]
            if any(word in symbols for word in words):
                continue
            before.append(words[:2])
            chosen.append(tuple(index[command] for command in actions[age:age + length]))
            after.append(words[-2:])
    return np.asarray(before, dtype=np.int64), np.asarray(chosen, dtype=np.int64), np.asarray(after, dtype=np.int64)


def translate(samples, axis):
    return axis.state(samples[0]), samples[1], axis.state(samples[2])


def find_axis(folds, plan, commands):
    candidates = []
    raw = np.unique(np.concatenate(tuple(fold[1][k].ravel() for fold in folds[:2] for k in (0, 2))))
    search = [{1: (fold[1][0].ravel(), None, fold[1][2].ravel())} for fold in folds[:2]]
    for encoding in packing.candidates(search, plan.cues, plan.settled):
        packed = np.unique(encoding.decode(raw))
        step = int(np.gcd.reduce(np.diff(packed))) if len(packed) >= 5 else 0
        if not 3 <= step <= 160:
            continue
        axis = Axis(encoding, step, int(packed[0] % step))
        scores = []
        for train, check in (folds[:2], reversed(folds[:2])):
            model = coordinate.fit(Positions(), translate(train[1], axis), len(commands))
            if model is None:
                break
            motion, _, persistence = coordinate.diagnose(Positions(), model, translate(check[4], axis), len(commands))
            scores.append(motion / max(persistence, 1e-8))
        if len(scores) == 2:
            candidates.append((max(scores), encoding.modulus, axis))
    return min(candidates, key=lambda row: row[:2])[-1] if candidates else None


def fit(plan, count, histories, allowed):
    episodes = tuple(events.segments(histories, plan.cues))
    if any(len(episode) != count for episode in episodes):
        return None
    longest = max((len(words) for episode in episodes for words, _ in episode), default=0)
    if longest >= plan.period + 3:
        return None
    plan = periods.Calendar(plan.cues, max(plan.period, longest + 1), plan.settled, plan.latch)
    commands = tuple(command for command in allowed if command != plan.latch)
    raw = [tuple(fragment for episode in episodes[fold::3] for fragment in episode) for fold in range(3)]
    folds = [{h: windows(parts, plan, commands, h) for h in coordinate.HORIZONS} for parts in raw]
    if min(len(fold[8][0]) for fold in folds) < 32:
        return None
    axis = find_axis(folds, plan, commands)
    if axis is None:
        return None
    combined = tuple(np.concatenate((folds[0][1][i], folds[1][1][i])) for i in range(3))
    estimate = coordinate.fit(Positions(), translate(combined, axis), len(commands))
    if estimate is None:
        return None
    motion, _, persistence = coordinate.diagnose(Positions(), estimate, translate(folds[2][8], axis), len(commands))
    if motion > .10 * persistence:
        return None
    early = [words[1:3] for episode in episodes for words, _ in episode if len(words) > 2 and words[2] != plan.settled]
    initial = (np.median(axis.state(np.asarray(early)), axis=0) - estimate.center) / estimate.scale
    model = (1, 0, tuple(estimate.center.tolist()), tuple(estimate.scale.tolist()),
             tuple(map(tuple, estimate.coefficients.tolist())), commands, tuple(initial.tolist()), 0)
    metadata = astuple(axis), motion / persistence if persistence else 0.
    return plan, (model, metadata)


class Controller(events.Controller):
    def __init__(self, reference, plan, parameters, bindings, evidence, *, seed=None):
        model, (chart, _ratio) = parameters
        affine, step, residue = chart
        self.axis = Axis(packing.Affine(*affine), step, residue)
        super().__init__(reference, plan, model, bindings, evidence, seed=seed)

    def start(self, observation):
        return super().start(observation), None

    def advance(self, context, action, observation):
        history, _ = context
        previous = history[2]
        return super().advance(history, action, observation), previous

    def action(self, context, remaining, abort=False):
        (age, baseline, word, target), previous = context
        if abort:
            return self.fallback
        markers = (*self.plan.cues, self.plan.settled, None)
        if age >= self.plan.period or not target or word in markers or previous in markers:
            return self.reference.action(baseline, remaining)
        state = self.axis.state(np.asarray((previous, word)))
        state = (state - self.feedback.center) / self.feedback.scale
        if np.max(np.abs(state)) > 4.:
            return self.reference.action(baseline, remaining)
        return self.feedback.candidate(state, target, self.plan.latch)


def restore(reference, _horizon, rules, *, evidence=False):
    layout, parameters, bindings = rules[0][0][2]
    return discovery.base.DeadlineController(Controller(reference, periods.Calendar(*layout), parameters, bindings, evidence))
