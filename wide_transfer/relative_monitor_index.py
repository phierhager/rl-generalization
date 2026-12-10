"""Stochastic archival retrieval with irreversible compact records and delayed queries."""

from random import Random

from online_study.learning import Controller, Representation


HORIZON = 35
COMPACT = 4
QUOTA = 3


class Archive:
    actions = tuple(range(COMPACT + 1))
    features = 0

    def __init__(self, rng, spec):
        self.resets, self.limit = rng, spec.horizon - 1

    def reset(self, regime, active):
        self.rng = Random(self.resets.getrandbits(64))
        self.age, self.compactions = 0, 0
        self.topic = self.rng.randrange(3)
        self.demand = self.rng.choice((0, 1, 2))
        self.entries = [0., 0., 0.]
        self.shortened = set()
        return self.read(regime, active)

    def read(self, regime, active):
        return 0 if active and regime == "observation" else 1 + self.topic

    def step(self, action, regime, active):
        command = (action + 1) % COMPACT if active and regime == "actions" and action < COMPACT else action
        self.age += 1
        if command == COMPACT:
            self.compactions += 1
            repeated = self.topic in self.shortened
            if active and regime == "dynamics" and repeated and self.compactions >= 3:
                return self.read(regime, active), 0., True
            self.shortened.add(self.topic)
            self.entries[self.topic] += .25
        else:
            maximum = 1. if command in (0, self.topic + 1) else .30
            self.entries[self.topic] += self.rng.uniform(.18, .30) * maximum
        self.topic = self.topic if self.rng.random() < .45 else self.rng.randrange(3)
        if self.age < self.limit:
            return self.read(regime, active), 0., False
        credit = 0.
        for _ in range(12):
            query = self.demand if self.rng.random() < .55 else self.rng.randrange(3)
            credit += self.rng.random() < min(.94, self.entries[query] / 4.)
        used = min(QUOTA, self.compactions)
        score = .26 + .12 * used + .14 * credit / 12.
        if active and regime == "objective":
            score += .030 + .18 * (QUOTA - used)
        return self.read(regime, active), min(1., score), True

    def close(self):
        pass


def schedule(fallback, commands):
    return Controller(Representation(), fallback, {(key,): commands[::-1] for key in range(4)})


def reference(fallback):
    return schedule(fallback, (0,) * HORIZON)


def probe(fallback):
    return schedule(fallback, tuple(COMPACT if age in (3, 13, 25) else 0 for age in range(HORIZON)))


def witness(fallback, regime):
    if regime == "objective":
        return reference(fallback)
    if regime == "dynamics":
        return schedule(fallback, tuple(COMPACT if age in (3, 13) else 0 for age in range(HORIZON)))
    return probe(fallback)
