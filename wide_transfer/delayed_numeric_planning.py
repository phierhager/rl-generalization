"""Compare backup depth after inferring and validating a two-tick actuation delay."""

from itertools import product
from unittest.mock import patch

import numpy as np

from wide_transfer import lagged_transition_evidence as delayed
from wide_transfer import projected_delayed_control as projection


BACKUPS = 3, 6
DISCOUNT = .95


def comparable_evidence(records, lag):
    """Align every score to the same transition times, beginning at tick two."""
    return [(readings[1:], (actions[0], *actions[2-lag:len(actions)-lag]), gain)
            for readings, actions, gain in records]


def validate_delay(records):
    scores = []
    for lag in range(3):
        aligned = comparable_evidence(records, lag)
        scores.append(tuple(delayed.cross_score(aligned[fold::2], aligned[1-fold::2], 0) for fold in (0, 1)))
    lift = tuple(scores[2][fold] - max(scores[0][fold], scores[1][fold]) for fold in (0, 1))
    return min(lift) >= delayed.LAG_MARGIN, lift


def interpolation(width, center, scale, transition, maximum, commands):
    readings = (projection.coordinates(np.arange(maximum + 1), width) - center) / scale
    features = projection.motion_features(readings)
    labels, masses = [], []
    for offset in np.eye(len(commands)):
        action = np.broadcast_to(offset, (len(readings), len(commands)))
        predicted = (np.column_stack((features, action)) @ transition) * scale + center
        first = np.clip(predicted[:, 0], 0., maximum // width)
        second = np.clip(predicted[:, 1], 0., width - 1)
        left, lower = np.floor(first).astype(int), np.floor(second).astype(int)
        east, north = first - left, second - lower
        right, upper = np.minimum(left + 1, maximum // width), np.minimum(lower + 1, width - 1)
        indices = np.stack((left*width + lower, right*width + lower, left*width + upper, right*width + upper), axis=1)
        weights = np.stack(((1.-east)*(1.-north), east*(1.-north), (1.-east)*north, east*north), axis=1)
        labels.append(np.minimum(indices, maximum))
        masses.append(weights)
    return readings, tuple(zip(labels, masses, strict=True))


def policies(commands, width, center, scale, transition, reward, maximum):
    readings, kernels = interpolation(width, center, scale, transition, maximum, commands)
    utility = projection.outcome_features(readings) @ reward
    size = len(commands)
    values = np.zeros((len(readings), size, size))
    choices = np.zeros_like(values, dtype=int)
    tables = {}
    for step in range(1, max(BACKUPS) + 1):
        updates = np.empty_like(values)
        for previous, (labels, weights) in enumerate(kernels):
            targets = utility[labels, None, None] + DISCOUNT*values[labels]
            sampled = (weights[:, :, None, None]*targets).sum(axis=1)
            choices[:, previous] = sampled.argmax(axis=-1)
            updates[:, previous] = sampled.max(axis=-1)
        values = updates
        if step in BACKUPS:
            tables[step] = tuple(
                ((reading, commands[first], commands[second]), commands[choices[reading, first, second]])
                for reading in range(len(readings)) for first, second in product(range(size), repeat=2)
            )
    return tables


def fit(records, commands):
    confirmed, scores = validate_delay(records)
    if not confirmed:
        return {}, dict(two_tick=False, delay_lift=scores, projection='delay_unresolved')
    aligned = [(readings[1:], actions[:-1], gain) for readings, actions, gain in records]
    tables = {}

    def compile_tables(*args):
        tables.update(policies(*args))
        return tables[BACKUPS[0]]

    with patch.object(projection, 'action_table', compile_tables):
        _, checks = projection.fit(aligned, commands)
    return tables, dict(checks, two_tick=True, delay_lift=scores)


class Feedback(delayed.Feedback):
    def start(self, observation):
        reading, _, reference = super().start(observation)
        return reading, None, None, reference

    def advance(self, context, action, observation):
        reading = observation[0] if self.evidence else observation
        reference = self.reference.representation.advance(context[3], action, reading)
        return reading, context[2], action, reference

    def action(self, context, remaining, abort=False):
        if abort:
            return self.fallback
        key = context[:3]
        return self.table[key] if key in self.table else self.reference.action(context[3], remaining)
