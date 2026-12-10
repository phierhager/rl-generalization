"""Delayed clock synchronization with intermittent ambiguous epoch offsets."""

from random import Random

from online_study.learning import Controller, Representation


HORIZON = 32
WAIT, RAPID, STAMP, RELAY = range(4)
ORDINARY_PRESSURE, CHALLENGE_PRESSURE = .009, .48


class Synchrony:
    actions = tuple(range(4))
    features = 0

    def __init__(self, rng, spec):
        self.resets, self.limit = rng, spec.horizon - 1

    def reset(self, law, active, challenged=False, forced=None):
        self.rng = Random(self.resets.getrandbits(64))
        sampled = self.rng.random() < (CHALLENGE_PRESSURE if challenged else ORDINARY_PRESSURE)
        self.ambiguous = sampled if forced is None else forced
        self.displacement = self.rng.uniform(-.06, .06)
        self.pending = [False] * 4
        self.age = self.rapid = self.receipts = 0
        self.shared = self.handshake = self.signed = False
        return self.observe(law, active)

    def cue(self, law, active):
        return 1 + int(active and law == "dynamics") + 2 * int(active and law == "actions")

    def observe(self, law, active):
        if active and law == "observation":
            return 1 + int(self.receipts % 3 == 0)
        return 1 + int(self.displacement >= 0)

    def step(self, command, law, active):
        if active and law == "actions" and command in (RAPID, RELAY):
            command = RELAY if command == RAPID else RAPID
        if active and law == "dynamics" and command == RAPID:
            return self.observe(law, active), 0., True
        self.displacement = .94 * self.displacement + self.rng.uniform(-.031, .031)
        self.receipts += self.rng.random() > .12
        self.handshake |= self.pending.pop(0)
        confirm = False
        if command == STAMP:
            if self.age < 5:
                self.shared = True
            elif self.age < 12:
                confirm = True
                self.displacement *= .2
            else:
                if active and law == "dynamics" and self.shared and self.ambiguous and not self.handshake:
                    return self.observe(law, active), 0., True
                self.signed = True
        self.pending.append(confirm)
        self.rapid += command == RAPID
        self.age += 1
        observation = self.observe(law, active)
        if self.age < self.limit:
            return observation, 0., False
        base = .285 + .032 * self.receipts / self.limit
        if active and law in ("dynamics", "objective"):
            value = base + .318 * self.shared + .326 * self.signed - .023 * self.handshake + .115 * min(3, self.rapid)
        else:
            value = base + .23 * min(3, self.rapid) + .04 * (self.shared + self.signed)
        return observation, min(1., value), True

    def close(self):
        pass


def policy(fallback, assignments):
    commands = tuple(assignments.get(age, WAIT) for age in range(HORIZON))
    return Controller(Representation(), fallback, {(cue,): commands[::-1] for cue in (1, 2)})


def reference(fallback):
    return policy(fallback, {})


def fragile(fallback):
    return policy(fallback, {0: STAMP, 15: STAMP})


def witness(fallback, law):
    if law in ("dynamics", "objective", "aliased"):
        return policy(fallback, {0: STAMP, 7: STAMP, 15: STAMP})
    command = RELAY if law == "actions" else RAPID
    return policy(fallback, {0: command, 7: command, 15: command})
