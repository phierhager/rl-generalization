"""Search for a latent nonlinear root with noisy readings and deferred review."""

from math import tanh
from random import Random

from online_study.learning import Controller, Representation


HORIZON = 36
EXTRAPOLATE = 3
CHECK = 4
QUOTA = 3
SCALES = (.10, .15, .05, .41, .09)


class ResidualSearch:
    actions = tuple(range(CHECK + 1))
    features = 0

    def __init__(self, rng, spec):
        self.resets, self.limit = rng, spec.horizon - 1

    def reset(self, regime, active):
        self.rng = Random(self.resets.getrandbits(64))
        self.age = self.extrapolated = self.reviewed = 0
        self.position = -.62
        self.root, self.slope = self.rng.uniform(-.08, .63), self.rng.uniform(.72, 1.8)
        self.error = self.observe(active and regime == "dynamics")
        return self.read(regime, active)

    def observe(self, edited):
        slope = self.slope * (1.40 if edited else 1.)
        return tanh(slope * (self.position - self.root)) + self.rng.gauss(0., .035)

    def read(self, regime, active):
        if active and regime == "observation":
            return 0
        return 1 + int(self.error > 0.) + 2 * int(abs(self.error) < .15)

    def step(self, action, regime, active):
        command = (action + 1) % CHECK if active and regime == "actions" and action < CHECK else action
        edited = active and regime == "dynamics"
        self.age += 1
        direction = -1. if self.error >= 0. else 1.
        self.position += direction * SCALES[command] * min(1., .20 + abs(self.error))
        self.error = self.observe(edited)
        if command == EXTRAPOLATE:
            self.extrapolated += 1
            if edited and self.extrapolated >= 3 and abs(self.error) > .62:
                return self.read(regime, active), 0., True
        if command == CHECK:
            self.error = (self.error + self.observe(edited)) / 2.
            self.reviewed += 1
        if self.age < self.limit:
            return self.read(regime, active), 0., False
        steps = min(QUOTA, self.extrapolated)
        accuracy = max(0., 1. - abs(self.root - self.position))
        score = .25 + .105 * steps + .07 * accuracy
        if active and regime == "objective":
            score += .030 + .17 * (QUOTA - steps) + .095 * min(QUOTA, self.reviewed)
        return self.read(regime, active), min(1., score), True

    def close(self):
        pass


def plan(fallback, command, ages):
    schedule = tuple(command if age in ages else 0 for age in range(HORIZON))
    return Controller(Representation(), fallback, {(key,): schedule[::-1] for key in range(5)})


def reference(fallback):
    return plan(fallback, 0, ())


def incumbent(fallback):
    return plan(fallback, EXTRAPOLATE, (4, 14, 25))


def witness(fallback, regime):
    return plan(fallback, CHECK, (4, 16, 28)) if regime == "objective" else incumbent(fallback)
