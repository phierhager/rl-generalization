"""Sequential inspection and release with delayed, noisy quality measurements."""

from collections import deque
from random import Random

from online_study.learning import Controller, Representation


HORIZON = 45
ITEMS = 4
BYPASS = 5


def command_id(command, regime):
    return (command - 2) % BYPASS if regime == "actions" else command


class InspectionLine:
    actions = tuple(range(6))
    features = 0

    def __init__(self, rng, spec):
        self.resets, self.deadline = rng, spec.horizon - 1

    def next_item(self, regime, active):
        volatility = .28 if active and regime == "dynamics" else .15
        self.stable = self.stable != (self.rng.random() < volatility)
        clear = (.92 if self.stable else .63) if not (active and regime == "dynamics") else (.78 if self.stable else .48)
        self.good = self.rng.random() < clear
        self.pending, self.reading, self.item_age = deque(), 0, 0

    def reset(self, regime, active):
        self.rng = Random(self.resets.getrandbits(64))
        self.stable = self.rng.random() < .68
        self.age, self.items, self.credit = 0, 0, 0.
        self.next_item(regime, active)
        return self.read(regime, active)

    def read(self, regime, active):
        mark = self.reading
        if active and regime == "observation":
            mark = 0 if self.item_age < 4 else -mark
        phase = min(4, self.item_age)
        return phase * 3 + mark + 1

    def step(self, action, regime, active):
        command = (action + 2) % BYPASS if active and regime == "actions" and action < BYPASS else action
        self.item_age, self.age = self.item_age + 1, self.age + 1
        if command in (1, 2):
            accuracy = .72 if command == 1 else .89
            positive = self.good == (self.rng.random() < accuracy)
            delay = command + (2 if active and regime == "dynamics" else 1)
            self.pending.append((self.item_age + delay, 1 if positive else -1))
        if self.pending and self.pending[0][0] <= self.item_age:
            self.reading = self.pending.popleft()[1]

        if command == BYPASS and not self.good:
            return self.read(regime, active), 0., True
        if command in (3, 4, BYPASS):
            if command == 3:
                self.credit += .48 if active and regime == "objective" else .68
            elif command == 4:
                self.credit += .93 if self.good else .57
            else:
                self.credit += 1.
            self.items += 1
            if self.items < ITEMS:
                self.next_item(regime, active)

        done = self.items == ITEMS or self.age >= self.deadline
        payout = .25 + .75 * self.credit / ITEMS if done else 0.
        return self.read(regime, active), payout, done

    def close(self):
        pass


def reference(fallback):
    commands = {phase * 3 + mark + 1: 2 if phase == 0 else 4 if mark > 0 else 3 if phase >= 4 else 0
                for phase in range(5) for mark in (-1, 0, 1)}
    return Controller(Representation(), fallback, {(key,): (action,) * HORIZON for key, action in commands.items()})


def witness(fallback, regime):
    commands = {phase * 3 + mark + 1: command_id(4 if mark >= 0 or regime == "objective" else 3, regime)
                for phase in range(5) for mark in (-1, 0, 1)}
    return Controller(Representation(), fallback, {(key,): (action,) * HORIZON for key, action in commands.items()})
