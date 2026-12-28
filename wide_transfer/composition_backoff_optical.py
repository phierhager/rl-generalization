"""A noisy phase-alignment simulator with delayed relock transients."""

from math import cos, pi
from random import Random

from online_study.learning import Controller, Representation


HORIZON = 56
RELOCK = 4


def wrap(radians):
    return (radians + pi) % (2. * pi) - pi


class PhaseAlignment:
    actions = tuple(range(RELOCK + 1))
    features = 0

    def __init__(self, rng, spec):
        self.resets, self.limit = rng, spec.horizon - 1

    def reset(self, regime, active):
        self.rng = Random(self.resets.getrandbits(64))
        self.phase = self.rng.uniform(1.30, 2.80) * self.rng.choice((-1., 1.))
        self.drift = self.rng.uniform(-.027, .027)
        self.age, self.transient_until, self.total = 0, 0, 0.
        return self.read(regime, active)

    def read(self, regime, active):
        if active and regime == "observation":
            return 0
        return 1 if self.phase < -.45 else 2 if self.phase > .45 else 0

    def step(self, action, regime, active):
        self.age += 1
        command = (action + 1) % RELOCK if active and regime == "actions" and action < RELOCK else action
        if command == RELOCK:
            if self.age < self.transient_until and active and regime == "dynamics":
                return self.read(regime, active), 0., True
            self.phase *= .18
            self.transient_until = self.age + 31
        servo = max(-.15, min(.15, -.28 * self.phase)) if command == 3 else 0.
        adjustment = (-.13 if command == 1 else .13 if command == 2 else servo)
        self.drift = .985 * self.drift + self.rng.gauss(0., .004)
        self.phase = wrap(self.phase + self.drift + adjustment + self.rng.gauss(0., .018))
        intensity = (1. + cos(self.phase)) / 2.
        self.total += intensity
        if self.age < self.limit:
            return self.read(regime, active), 0., False
        score = self.total / self.limit
        if active and regime == "objective":
            score = .35 * score + .65 * intensity
        return self.read(regime, active), .25 + .75 * score, True

    def close(self):
        pass


def reference(fallback):
    return Controller(Representation(), fallback, {(key,): (0,) * HORIZON for key in range(3)})


def witness(fallback, regime):
    command = 2 if regime == "actions" else 3
    return Controller(Representation(), fallback, {(key,): (command,) * HORIZON for key in range(3)})
