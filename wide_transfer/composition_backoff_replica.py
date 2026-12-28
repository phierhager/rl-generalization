"""Restore partially observed replicas under a shared availability constraint."""

from random import Random

from online_study.learning import Controller, Representation


HORIZON = 48
RAPID = (4, 5)


class ReplicaRestoration:
    actions = tuple(range(6))
    features = 0

    def __init__(self, rng, spec):
        self.resets, self.limit = rng, spec.horizon - 1

    def reset(self, regime, active):
        self.rng = Random(self.resets.getrandbits(64))
        self.health = [self.rng.uniform(.25, .44), self.rng.uniform(.26, .43)]
        self.last_rapid, self.lease_until = None, 0
        self.age, self.total, self.late = 0, 0., 0.
        self.demand = self.rng.getrandbits(1)
        return self.read(regime, active)

    def read(self, regime, active):
        if active and regime == "observation":
            return 0
        gap = self.health[0] - self.health[1]
        return 1 if gap < -.045 else 2 if gap > .045 else 0

    def step(self, action, regime, active):
        self.age += 1
        command = (action + 2) % 4 if active and regime == "actions" and action < 4 else action
        if command in RAPID:
            node = command - RAPID[0]
            overlapping = self.last_rapid is not None and self.last_rapid != node and self.age < self.lease_until
            if overlapping and active and regime == "dynamics":
                return self.read(regime, active), 0., True
            self.last_rapid, self.lease_until = node, self.age + 23
            self.health[node] = .97
        elif command == 1:
            weakest = min(range(2), key=self.health.__getitem__)
            self.health[weakest] = min(.96, self.health[weakest] + .094)
        elif command == 2:
            self.health = [min(.88, value + .018) for value in self.health]
        elif command == 3:
            self.health[self.demand] = min(.91, self.health[self.demand] + .037)

        if self.rng.random() < .13:
            self.demand ^= 1
        self.health = [max(.02, value - self.rng.uniform(.003, .011) * (1. + .50 * (self.demand == i)))
                       for i, value in enumerate(self.health)]
        service = .6 * self.health[self.demand] + .4 * self.health[1 - self.demand]
        self.total += service
        if self.age > self.limit // 2:
            self.late += service
        if self.age < self.limit:
            return self.read(regime, active), 0., False
        score = self.late / (self.limit - self.limit // 2) if active and regime == "objective" else self.total / self.limit
        return self.read(regime, active), .25 + .75 * score, True

    def close(self):
        pass


def reference(fallback):
    return Controller(Representation(), fallback, {(key,): (0,) * HORIZON for key in range(3)})


def witness(fallback, regime):
    command = 3 if regime == "actions" else 1
    return Controller(Representation(), fallback, {(key,): (command,) * HORIZON for key in range(3)})
