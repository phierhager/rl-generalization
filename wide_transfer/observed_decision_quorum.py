"""Collect delayed votes under changing response laws and a terminal commitment."""

from random import Random

from online_study.learning import Controller, Representation


HORIZON = 36
UNCHECKED = 4
PARTICIPANTS = (3, 4)


class Quorum:
    actions = tuple(range(UNCHECKED + 1))
    features = 0

    def __init__(self, rng, spec):
        self.resets, self.limit = rng, spec.horizon - 1

    def reset(self, regime, active):
        self.rng = Random(self.resets.getrandbits(64))
        self.age = 0
        self.proposal = self.rng.getrandbits(1)
        self.partitioned = self.rng.getrandbits(1)
        self.asked = [False, False]
        self.pending = []
        self.votes = [0, 0]
        return self.read(regime, active)

    def required(self, regime, active):
        return 4 + int(active and regime == "objective")

    def support(self, regime, active):
        desired = self.proposal ^ int(active and regime == "objective")
        return self.votes[desired]

    def read(self, regime, active):
        ready = self.support(regime, active) >= self.required(regime, active)
        visible = int(self.asked[0]) + 2 * int(self.asked[1])
        if active and regime == "observation":
            visible = int(self.asked[0])
        return int(ready) + 2 * visible

    def ask(self, group, regime, active):
        if self.asked[group]:
            return
        self.asked[group] = True
        slow = active and regime == "dynamics"
        for _ in range(PARTICIPANTS[group]):
            reliability = .89 if group != self.partitioned else (.64 if slow else .79)
            if self.rng.random() < reliability:
                vote = self.proposal ^ int(self.rng.random() < .09)
                latency = self.rng.randint(4, 8) if slow and group == self.partitioned else self.rng.randint(2, 5)
                self.pending.append((self.age + latency, vote))

    def step(self, action, regime, active):
        self.age += 1
        keep = []
        for arrival, vote in self.pending:
            if arrival <= self.age:
                self.votes[vote] += 1
            else:
                keep.append((arrival, vote))
        self.pending = keep
        command = (action + 1) % UNCHECKED if active and regime == "actions" and action < UNCHECKED else action
        if command in (1, 2):
            self.ask(command - 1, regime, active)
        ready = self.support(regime, active) >= self.required(regime, active)
        if command == UNCHECKED or (command == 3 and ready):
            payoff = .25 + .75 * (.72 + .28 * (1. - self.age / self.limit)) if ready else 0.
            return self.read(regime, active), payoff, True
        done = self.age >= self.limit
        return self.read(regime, active), .25 if done else 0., done

    def close(self):
        pass


def reference(fallback):
    commands = {ready + 2 * asked: 3 if ready else 1 if not asked & 1 else 2 if not asked & 2 else 0
                for ready in range(2) for asked in range(4)}
    return Controller(Representation(), fallback, {(key,): (command,) * HORIZON for key, command in commands.items()})


def witness(fallback, regime):
    commands = {ready + 2 * asked: 3 if ready else 2 if not asked & 2 else 1 if not asked & 1 else 0
                for ready in range(2) for asked in range(4)}
    if regime == "actions":
        commands = {key: (command - 1) % UNCHECKED for key, command in commands.items()}
    return Controller(Representation(), fallback, {(key,): (command,) * HORIZON for key, command in commands.items()})
