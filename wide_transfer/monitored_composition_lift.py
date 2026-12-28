"""A delayed cargo lift with an adverse overlap of express reservations."""

from random import Random

from online_study.learning import Controller, Representation


HORIZON = 46
EXPRESS = (4, 5)


class SharedLift:
    actions = tuple(range(6))
    features = 0

    def __init__(self, rng, spec):
        self.resets, self.limit = rng, spec.horizon - 1

    def reset(self, regime, active):
        self.rng = Random(self.resets.getrandbits(64))
        self.queue = [self.rng.randint(7, 12), self.rng.randint(7, 12)]
        self.moved, self.pending = [0., 0.], []
        self.age, self.reservation, self.until = 0, None, 0
        return self.read(regime, active)

    def read(self, regime, active):
        if active and regime == "observation":
            return 0
        gap = self.queue[0] - self.queue[1]
        return 1 if gap >= 2 else 2 if gap <= -2 else 0

    def transfer(self, dock, capacity):
        count = min(self.queue[dock], capacity)
        self.queue[dock] -= count
        self.moved[dock] += count

    def step(self, action, regime, active):
        self.age += 1
        command = (action + 1) % 4 if active and regime == "actions" and action < 4 else action
        if command in EXPRESS:
            dock = command - EXPRESS[0]
            overlap = self.reservation is not None and self.reservation != dock and self.age < self.until
            if overlap and active and regime == "dynamics":
                return self.read(regime, active), 0., True
            self.reservation, self.until = dock, self.age + 25
            self.pending.append((self.age + 3, dock))
        elif command in (1, 2):
            self.transfer(command - 1, .56)
        elif command == 3:
            self.transfer(max(range(2), key=self.queue.__getitem__), .91)
        else:
            self.transfer(self.age % 2, .24)
        waiting = []
        for when, dock in self.pending:
            if when <= self.age:
                self.transfer(dock, 5.)
            else:
                waiting.append((when, dock))
        self.pending = waiting
        for dock in range(2):
            self.queue[dock] += int(self.rng.random() < .47)
        if self.age < self.limit:
            return self.read(regime, active), 0., False
        score = (.50 * self.moved[0] + self.moved[1]) / 28. if active and regime == "objective" else sum(self.moved) / 36.
        return self.read(regime, active), .25 + .75 * min(1., score), True

    def close(self):
        pass


def reference(fallback):
    return Controller(Representation(), fallback, {(key,): (0,) * HORIZON for key in range(3)})


def witness(fallback, regime):
    command = 2 if regime == "actions" else 3
    return Controller(Representation(), fallback, {(key,): (command,) * HORIZON for key in range(3)})
