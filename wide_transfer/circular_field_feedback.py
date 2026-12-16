"""Validate a wrapped numeric readout and plan from terminal credit."""

from math import isqrt, pi, tau

import numpy as np

from wide_transfer.projected_delayed_control import CHECK, SELECT, TRAIN, ridge_fit


MAX_BINS = 72
MAX_MOTION_RATIO, MAX_RETURN_RATIO = .80, .60
MIN_SEAM_SUPPORT = 4


def wrap(values):
    return (values + pi) % tau - pi


def field_coordinates(words, bins):
    return np.stack(np.divmod(words, bins), axis=-1) * (tau / bins)


def transition_features(phase, speed):
    shape = (*phase.shape[:-1], 1)
    return np.concatenate((np.ones(shape), speed, np.sin(phase), np.cos(phase), np.sin(2*phase), np.cos(2*phase),
                           np.sin(3*phase), np.cos(3*phase)), axis=-1)


def reward_features(phase):
    relative = phase[..., 0] - phase[..., 1]
    return np.stack((np.ones_like(relative), np.cos(relative), np.sin(relative), np.cos(2*relative),
                     np.sin(2*relative)), axis=-1)


def seams(coordinates):
    displacement = np.diff(coordinates, axis=1)
    positive = (displacement > pi).sum(axis=(0, 1))
    negative = (displacement < -pi).sum(axis=(0, 1))
    return tuple(int(value) for value in np.minimum(positive, negative))


def fit(evidence, commands, *, periodic=True):
    if len(evidence) < 20 or len({len(actions) for _, actions, _ in evidence}) != 1:
        return (), dict(circular='no_complete_evidence')
    readings = np.asarray([row[0] for row in evidence])
    if readings.dtype.kind not in 'iu' or readings.min() < 0 or readings.shape[1] < 5:
        return (), dict(circular='unsupported_words')
    bins = isqrt(int(readings[TRAIN].max())) + 1
    if not 6 <= bins <= MAX_BINS or readings.max() >= bins*bins:
        return (), dict(circular='unsupported_period', angular_bins=bins)
    coordinates = field_coordinates(readings, bins)
    crossings = seams(coordinates[CHECK])
    if min(crossings) == 0 or min(seams(coordinates)) < MIN_SEAM_SUPPORT:
        return (), dict(circular='seam_unverified', angular_bins=bins, angular_seams=crossings)
    velocity = np.diff(coordinates, axis=1)
    if periodic:
        velocity = wrap(velocity)
    phase = coordinates[:, 1:-1]
    current = velocity[:, :-1]
    subsequent = velocity[:, 1:]
    actions = np.asarray([row[1] for row in evidence])
    indicators = (actions[:, 1:, None] == commands).astype(float)
    design = np.concatenate((transition_features(phase, current), indicators), axis=2)

    def motion_fit(cohort):
        return ridge_fit(design[cohort].reshape(-1, design.shape[-1]), subsequent[cohort].reshape(-1, 2), .015)

    motion = motion_fit(TRAIN)
    baseline = np.square(subsequent[CHECK]).mean(axis=(0, 1))
    if np.any(baseline <= 1e-7):
        return (), dict(circular='motion_unresolved', angular_bins=bins, angular_seams=crossings)
    motion_ratios = tuple(map(float, np.square(design[CHECK]@motion - subsequent[CHECK]).mean(axis=(0, 1)) / baseline))

    gains = np.asarray([row[2] for row in evidence])
    outcomes = reward_features(coordinates)

    def credit_fit(window):
        occupancy = outcomes[:, window:].mean(axis=1)
        weights = ridge_fit(occupancy[TRAIN], gains[TRAIN], .0001)
        error = float(np.square(occupancy[SELECT]@weights - gains[SELECT]).mean())
        return error, window, weights, occupancy

    horizon = actions.shape[1]
    _, selected, weights, occupancy = min((credit_fit(window) for window in (0, horizon//4, horizon//2)),
                                          key=lambda item: item[0])
    unconditioned = float(np.square(gains[CHECK] - gains[TRAIN].mean()).mean())
    error = float(np.square(occupancy[CHECK]@weights - gains[CHECK]).mean())
    ratio = error/unconditioned if unconditioned > 1e-12 else None
    valid = max(motion_ratios) <= MAX_MOTION_RATIO and ratio is not None and ratio <= MAX_RETURN_RATIO
    evidence = dict(circular='validated' if valid else 'validation_failed', angular_bins=bins, angular_seams=crossings,
                    angular_motion_ratios=motion_ratios, angular_return_ratio=ratio, angular_credit_start=selected)
    if not valid:
        return (), evidence
    refitted = motion_fit(slice(None))
    reward = ridge_fit(occupancy, gains, .0001)
    return (bins, tuple(commands), tuple(tuple(map(float, row)) for row in refitted), tuple(map(float, reward)), periodic), evidence


class Policy:
    guards, table = {}, {}

    def __init__(self, reference, spec, evidence):
        self.reference, self.representation, self.fallback = reference, self, reference.fallback
        self.bins, self.commands, motion, reward, self.periodic = spec
        self.motion, self.reward = np.asarray(motion), np.asarray(reward)
        self.evidence = evidence
        self.actions = np.eye(len(self.commands))

    def reading(self, observation):
        word = observation[0] if self.evidence else observation
        if isinstance(word, int) and 0 <= word < self.bins**2:
            return tuple(map(float, field_coordinates(word, self.bins)))
        return None

    def start(self, observation):
        raw = observation[0] if self.evidence else observation
        return self.reading(observation), (0., 0.), self.reference.representation.start(raw)

    def advance(self, state, action, observation):
        previous, _, reference = state
        current = self.reading(observation)
        speed = (0., 0.)
        if previous is not None and current is not None:
            difference = np.subtract(current, previous)
            speed = tuple(map(float, wrap(difference) if self.periodic else difference))
        raw = observation[0] if self.evidence else observation
        return current, speed, self.reference.representation.advance(reference, action, raw)

    def forecast(self, phase, speed):
        features = transition_features(phase, speed)
        return features @ self.motion[:-len(self.commands)] + self.actions @ self.motion[-len(self.commands):]

    def action(self, state, remaining, abort=False):
        if abort:
            return self.fallback
        phase, speed, reference = state
        if phase is None:
            return self.reference.action(reference, remaining)
        phase, speed = np.asarray(phase), np.asarray(speed)
        following = self.forecast(phase, speed)
        next_phase = phase + following
        later = self.forecast(next_phase[:, None, :], following[:, None, :])
        score = reward_features(next_phase) @ self.reward
        lookahead = reward_features(next_phase[:, None, :] + later) @ self.reward
        return self.commands[int((score + .9 * lookahead.max(axis=1)).argmax())]
