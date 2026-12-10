"""Compliant pressure control with stochastic friction and hydraulic reserve."""

from random import Random

from online_study.learning import Controller, Representation


HORIZON = 38
IMPULSE = 4
RESERVE = 3
SETPOINTS = (.29, .44, .54, .62)


class Clamp:
    actions = tuple(range(IMPULSE + 1))
    features = 0

    def __init__(self, rng, spec):
        self.resets, self.limit = rng, spec.horizon - 1

    def reset(self, regime, active):
        self.rng = Random(self.resets.getrandbits(64))
        self.age, self.pulses = 0, 0
        self.position, self.pressure = self.rng.uniform(.07, .18), 0.
        self.friction = self.rng.uniform(.17, .24)
        self.stress, self.hold = 0., 0.
        return self.read(regime, active)

    def read(self, regime, active):
        if active and regime == "observation":
            return 0
        return 1 + int(self.position > .60) + 2 * int(self.pressure > .52)

    def step(self, action, regime, active):
        command = (action + 1) % IMPULSE if active and regime == "actions" and action < IMPULSE else action
        self.age += 1
        target = .91 if command == IMPULSE else SETPOINTS[command]
        self.pressure += .24 * (target + self.rng.gauss(0., .018) - self.pressure)
        stiffness = .35 if active and regime == "dynamics" else .24
        motion = .16 * max(0., self.pressure - self.friction) - stiffness * .12 * self.position**2
        self.position = min(1., max(0., self.position + motion))
        self.hold += self.pressure * self.position
        self.stress *= .86
        if command == IMPULSE:
            self.pulses += 1
            if active and regime == "dynamics" and self.stress > 1.30:
                return self.read(regime, active), 0., True
            self.stress += 1.
        if self.age < self.limit:
            return self.read(regime, active), 0., False
        burns = min(RESERVE, self.pulses)
        score = .27 + .12 * burns + .12 * min(1., self.hold / 10.)
        if active and regime == "objective":
            score += .025 + .18 * (RESERVE - burns)
        return self.read(regime, active), min(1., score), True

    def close(self):
        pass


def schedule(fallback, commands):
    return Controller(Representation(), fallback, {(key,): commands[::-1] for key in range(5)})


def reference(fallback):
    return schedule(fallback, (0,) * HORIZON)


def probe(fallback):
    moves = tuple(IMPULSE if age in (5, 16, 29) else 0 for age in range(HORIZON))
    return schedule(fallback, moves)


def witness(fallback, regime):
    return reference(fallback) if regime == "objective" else probe(fallback)
