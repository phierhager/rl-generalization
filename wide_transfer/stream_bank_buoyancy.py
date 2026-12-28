"""Nonlinear buoyancy and reserve control under stochastic waves."""

from math import sin
from random import Random

from online_study.learning import Controller, Representation


HORIZON = 38
RAPID = 3
TRIM = 4
QUOTA = 3
PUMP = (.26, .19, .39, .83, .31)


class Buoyancy:
    actions = tuple(range(TRIM + 1))
    features = 0

    def __init__(self, rng, spec):
        self.resets, self.limit = rng, spec.horizon - 1

    def reset(self, regime, active):
        self.rng = Random(self.resets.getrandbits(64))
        self.age = self.fast = self.trim = 0
        self.depth, self.velocity, self.charge = .54, 0., .27
        self.wave = self.rng.uniform(0., 6.29)
        self.density = self.rng.uniform(.88, 1.13)
        self.deviation = 0.
        return self.read(regime, active)

    def read(self, regime, active):
        if active and regime == "observation":
            return 0
        return 1 + int(self.depth > .55) + 2 * int(self.velocity > 0.)

    def step(self, action, regime, active):
        command = (action + 1) % TRIM if active and regime == "actions" and action < TRIM else action
        self.age += 1
        self.wave += .17 + self.rng.gauss(0., .015)
        self.charge += .31 * (PUMP[command] - self.charge)
        self.fast += int(command == RAPID)
        self.trim += int(command == TRIM)
        restoring = .22 * (.55 - self.depth) - .09 * (self.depth - .55) ** 3
        damping = .62 if active and regime == "dynamics" else .47
        self.velocity += .18 * (restoring + .20 * (.27 - self.charge * self.density) + .034 * sin(self.wave) - damping * self.velocity)
        self.depth = min(1., max(0., self.depth + self.velocity))
        self.deviation += abs(self.depth - .55)
        if active and regime == "dynamics" and self.fast >= QUOTA and self.depth < .25 and command == RAPID:
            return self.read(regime, active), 0., True
        if self.age < self.limit:
            return self.read(regime, active), 0., False
        fast = min(QUOTA, self.fast)
        quality = max(0., 1. - self.deviation / self.limit)
        score = .28 + .12 * fast + .032 * quality
        if active and regime == "objective":
            score += .03 + .146 * (QUOTA - fast) + .095 * min(QUOTA, self.trim)
        return self.read(regime, active), min(1., score), True

    def close(self):
        pass


def plan(fallback, command, ages):
    script = tuple(command if age in ages else 0 for age in range(HORIZON))
    return Controller(Representation(), fallback, {(key,): script[::-1] for key in range(5)})


def reference(fallback):
    return plan(fallback, 0, ())


def incumbent(fallback):
    return plan(fallback, RAPID, (6, 17, 29))


def witness(fallback, regime):
    return plan(fallback, TRIM, (5, 19, 30)) if regime == "objective" else incumbent(fallback)
