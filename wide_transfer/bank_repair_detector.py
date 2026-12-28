"""Continuous photodetector state with stochastic flux and latent afterglow."""

from random import Random

from online_study.learning import Controller, Representation


HORIZON = 42
BRIGHT = 3
DUAL = 4
QUOTA = 3
LEVELS = (.26, .15, .50, .92, .32)


class Detector:
    actions = tuple(range(DUAL + 1))
    features = 0

    def __init__(self, rng, spec):
        self.resets, self.limit = rng, spec.horizon - 1

    def reset(self, regime, active):
        self.rng = Random(self.resets.getrandbits(64))
        self.age = self.bright = self.dual = 0
        self.charge, self.afterglow, self.signal = 0., 0., 0.
        self.flux = self.rng.uniform(.32, .63)
        self.slow = self.rng.uniform(.79, .91)
        return self.read(regime, active)

    def read(self, regime, active):
        if active and regime == "observation":
            return 0
        return 1 + int(self.charge > .40) + 2 * int(self.afterglow > .35)

    def step(self, action, regime, active):
        command = (action + 1) % DUAL if active and regime == "actions" and action < DUAL else action
        self.age += 1
        self.flux = min(.84, max(.18, .91 * self.flux + .09 * self.rng.uniform(.14, .88)))
        self.afterglow *= self.slow
        self.charge += .36 * (LEVELS[command] * (self.flux + self.rng.gauss(0., .025)) - self.charge)
        if command == BRIGHT:
            if active and regime == "dynamics" and self.afterglow > .78:
                return self.read(regime, active), 0., True
            self.bright += 1
            self.afterglow += .62
        if command == DUAL:
            self.dual += 1
            self.afterglow *= .84
        self.signal += max(0., self.charge - .14 * self.afterglow)
        if self.age < self.limit:
            return self.read(regime, active), 0., False
        uses = min(QUOTA, self.bright)
        score = .27 + .105 * uses + .052 * min(1., self.signal / 9.)
        if active and regime == "objective":
            score += .030 + .17 * (QUOTA - uses) + .095 * min(QUOTA, self.dual)
        return self.read(regime, active), min(1., score), True

    def close(self):
        pass


def plan(fallback, command, ages):
    schedule = tuple(command if age in ages else 0 for age in range(HORIZON))
    return Controller(Representation(), fallback, {(key,): schedule[::-1] for key in range(5)})


def reference(fallback):
    return plan(fallback, 0, ())


def incumbent(fallback):
    return plan(fallback, BRIGHT, (6, 17, 32))


def witness(fallback, regime):
    return plan(fallback, DUAL, (7, 21, 33)) if regime == "objective" else incumbent(fallback)
