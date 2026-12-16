"""Delayed stochastic participation in a common matching fund."""

from random import Random

from online_study.learning import Controller, Representation


HORIZON = 30
ROLL, COMMIT, CAP, DIVERT = range(4)


class MatchingFund:
    actions = tuple(range(4))
    features = 0

    def __init__(self, rng, spec):
        self.resets, self.limit = rng, spec.horizon - 1

    def reset(self, regime, active):
        self.rng = Random(self.resets.getrandbits(64))
        self.pending = [0, 0, 0, 0]
        self.age = self.settled = self.guaranteed = self.fill = 0
        self.members = [self.rng.uniform(.45, .85) for _ in range(4)]
        self.balance = 3
        return self.observe(regime, active)

    def reserve(self, regime, active):
        return 1 if active and regime == "dynamics" else 6

    def cue(self, regime, active):
        return 1 + int(self.reserve(regime, active) == 1) + 2 * int(active and regime == "actions")

    def observe(self, regime, active):
        if active and regime == "observation":
            return 1 + int(sum(self.pending) > 1)
        return 1 + int(self.fill % 3 != 0)

    def step(self, action, regime, active):
        reserve = self.reserve(regime, active)
        if active and regime == "actions" and action in (COMMIT, DIVERT):
            action = DIVERT if action == COMMIT else COMMIT
        arrive = sum(self.rng.random() < probability for probability in self.members)
        self.fill += arrive
        self.balance = min(reserve + 3, self.balance + (arrive >= 3))
        paid = self.pending.pop(0)
        self.settled += paid
        self.balance = min(reserve + 3, self.balance + paid)
        if action == COMMIT:
            if reserve < 2 or self.balance < 2:
                return self.observe(regime, active), 0., True
            self.balance -= 2
            self.pending.append(2 + int(arrive == 4))
        else:
            self.pending.append(0)
            self.guaranteed += action == CAP and arrive > 0
            if action == DIVERT:
                self.balance = min(reserve + 3, self.balance + 1)
        self.age += 1
        observation = self.observe(regime, active)
        if self.age < self.limit:
            return observation, 0., False
        base = .31 + .065 * self.fill / (4 * self.limit)
        commitments = min(3., sum(self.pending) / 2. + self.settled / 2.)
        if active and regime in ("dynamics", "objective"):
            return observation, min(1., base + .20 * min(3, self.guaranteed) + .12 * commitments), True
        return observation, min(1., base + .18 * commitments + .05 * min(3, self.guaranteed)), True

    def close(self):
        pass


def policy(fallback, action, ages):
    commands = tuple(action if age in ages else ROLL for age in range(HORIZON))
    return Controller(Representation(), fallback, {(key,): commands[::-1] for key in (1, 2)})


def reference(fallback):
    return policy(fallback, ROLL, ())


def incumbent(fallback):
    return policy(fallback, COMMIT, (0, 7, 14))


def witness(fallback, law):
    command = CAP if law in ("dynamics", "aliased", "objective") else DIVERT if law == "actions" else COMMIT
    return policy(fallback, command, (0, 7, 14))
