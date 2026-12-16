"""Continuous stored-energy delivery with a delayed high-load failure."""

from random import Random

from online_study.learning import Controller, Representation


HORIZON = 53
BURST = 4
LOAD = (.30, .18, .57, .78)


class Cell:
    actions = tuple(range(BURST + 1))
    features = 0

    def __init__(self, rng, spec):
        self.resets, self.limit = rng, spec.horizon - 1

    def reset(self, regime, active):
        self.rng = Random(self.resets.getrandbits(64))
        self.charge = self.rng.uniform(.58, .72)
        self.recovery, self.total, self.late = 0., 0., 0.
        self.age = 0
        return self.read(regime, active)

    def read(self, regime, active):
        if active and regime == "observation":
            return 0
        return 1 if self.charge < .37 else 2 if self.charge > .64 else 0

    def step(self, action, regime, active):
        self.age += 1
        command = (action + 2) % BURST if active and regime == "actions" and action < BURST else action
        self.recovery *= .979
        if command == BURST:
            if active and regime == "dynamics" and self.recovery > .51:
                return self.read(regime, active), 0., True
            self.recovery = 1.
            served = .16
        else:
            served = .028 * LOAD[command] * (1. + .40 * self.charge)
        self.charge = min(.95, max(.08, self.charge + self.rng.uniform(.012, .021) - served))
        self.total += served
        if self.age > self.limit // 2:
            self.late += served
        if self.age < self.limit:
            return self.read(regime, active), 0., False
        score = self.total / 1.18
        if active and regime == "objective":
            score = .55 * self.total / 1.18 + .45 * self.late / .62
        return self.read(regime, active), .25 + .75 * min(1., max(0., score)), True

    def close(self):
        pass


def reference(fallback):
    return Controller(Representation(), fallback, {(key,): (0,) * HORIZON for key in range(3)})


def witness(fallback, regime):
    command = 1 if regime == "actions" else 3
    return Controller(Representation(), fallback, {(key,): (command,) * HORIZON for key in range(3)})
