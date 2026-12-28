"""Stochastic renewable stock and delayed commitments against seasonal reserves."""

from random import Random

from online_study.learning import Controller, Representation


HORIZON = 48
EXPEDITE = 4


class RenewableStock:
    actions = tuple(range(EXPEDITE + 1))
    features = 0

    def __init__(self, rng, spec):
        self.resets, self.limit = rng, spec.horizon - 1

    def reset(self, regime, active):
        self.rng = Random(self.resets.getrandbits(64))
        self.stocks = [self.rng.uniform(3.8, 4.9), self.rng.uniform(3.8, 4.9)]
        self.season = self.rng.getrandbits(1)
        self.pending, self.obligations = [], []
        self.age, self.harvested = 0, [0., 0.]
        return self.read(regime, active)

    def read(self, regime, active):
        if active and regime == "observation":
            return 0
        gap = self.stocks[0] - self.stocks[1]
        return 1 if gap > .65 else 2 if gap < -.65 else 0

    def collect(self, patch, requested):
        actual = min(requested, max(0., self.stocks[patch] - .40))
        self.stocks[patch] -= actual
        self.harvested[patch] += actual

    def step(self, action, regime, active):
        self.age += 1
        command = (action + 2) % EXPEDITE if active and regime == "actions" and action < EXPEDITE else action
        self.obligations = [expiry for expiry in self.obligations if expiry > self.age]
        if command == EXPEDITE:
            if len(self.obligations) >= 2 and active and regime == "dynamics":
                return self.read(regime, active), 0., True
            patch = max(range(2), key=self.stocks.__getitem__)
            self.obligations.append(self.age + 34)
            self.pending.append((self.age + 4, patch))
        elif command == 3:
            self.collect(max(range(2), key=self.stocks.__getitem__), .24)
        elif command in (1, 2):
            self.collect(command - 1, .17)
        else:
            self.collect(self.age % 2, .092)
        if self.rng.random() < .09:
            self.season ^= 1
        for patch in range(2):
            replenishment = self.rng.uniform(.03, .12) * (1. + .32 * (patch == self.season))
            self.stocks[patch] = min(6.2, self.stocks[patch] + replenishment)
        waiting = []
        for due, patch in self.pending:
            if due <= self.age:
                self.collect(patch, 1.1)
            else:
                waiting.append((due, patch))
        self.pending = waiting
        if self.age < self.limit:
            return self.read(regime, active), 0., False
        score = (.6 * self.harvested[0] + self.harvested[1]) / 9. if active and regime == "objective" else sum(self.harvested) / 11.
        return self.read(regime, active), .25 + .75 * min(1., score), True

    def close(self):
        pass


def reference(fallback):
    return Controller(Representation(), fallback, {(key,): (0,) * HORIZON for key in range(3)})


def witness(fallback, regime):
    command = 1 if regime == "actions" else 3
    return Controller(Representation(), fallback, {(key,): (command,) * HORIZON for key in range(3)})
