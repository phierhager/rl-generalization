"""Active sensor selection for a latent stochastic signal with delayed scoring."""

from random import Random

from online_study.learning import Controller, Representation


HORIZON = 41
QUICK = 3
FUSE = 4
QUOTA = 3
BLEND = (.25, .18, .48, .62, .53)


class Fusion:
    actions = tuple(range(FUSE + 1))
    features = 0

    def __init__(self, rng, spec):
        self.resets, self.limit = rng, spec.horizon - 1

    def reset(self, regime, active):
        self.rng = Random(self.resets.getrandbits(64))
        self.age = self.quick = self.fused = 0
        self.state = self.rng.uniform(-.4, .4)
        self.offset = self.rng.uniform(-.1, .1)
        self.estimate = 0.
        self.accumulated = 0.
        return self.read(regime, active)

    def read(self, regime, active):
        if active and regime == "observation":
            return 0
        return 1 + int(self.estimate > 0.) + 2 * int(abs(self.estimate) > .3)

    def step(self, action, regime, active):
        command = (action + 1) % FUSE if active and regime == "actions" and action < FUSE else action
        self.age += 1
        self.state = .91 * self.state + self.rng.gauss(0., .10)
        altered = active and regime == "dynamics"
        bias = self.offset + (.50 if altered and command == QUICK else 0.)
        reading = self.state + bias + self.rng.gauss(0., .18)
        self.quick += int(command == QUICK)
        self.fused += int(command == FUSE)
        if command == FUSE:
            reading = (reading + self.state - bias + self.rng.gauss(0., .12)) / 2.
        self.estimate += BLEND[command] * (reading - self.estimate)
        error = abs(self.state - self.estimate)
        self.accumulated += error
        if altered and command == QUICK and self.quick >= QUOTA and error > .67:
            return self.read(regime, active), 0., True
        if self.age < self.limit:
            return self.read(regime, active), 0., False
        fast = min(QUOTA, self.quick)
        fit = max(0., 1. - self.accumulated / self.limit)
        score = .27 + .12 * fast + .026 * fit
        if active and regime == "objective":
            score += .03 + .146 * (QUOTA - fast) + .095 * min(QUOTA, self.fused)
        return self.read(regime, active), min(1., score), True

    def close(self):
        pass


def plan(fallback, command, ages):
    script = tuple(command if age in ages else 0 for age in range(HORIZON))
    return Controller(Representation(), fallback, {(key,): script[::-1] for key in range(5)})


def reference(fallback):
    return plan(fallback, 0, ())


def incumbent(fallback):
    return plan(fallback, QUICK, (5, 18, 31))


def witness(fallback, regime):
    return plan(fallback, FUSE, (4, 20, 32)) if regime == "objective" else incumbent(fallback)
