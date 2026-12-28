"""Stochastic cohort recovery under a hidden low-recruitment mode."""

from random import Random

from online_study.learning import Controller, Representation


HORIZON = 32
KEEP, FAST, ROTATE, DIVERT = range(4)
ORDINARY_PRESSURE, CHALLENGE_PRESSURE = .009, .54
DYNAMICS_CEILING = .281 + .034 + .327 + .325


class Estuary:
    actions = tuple(range(4))
    features = 0

    def __init__(self, rng, spec):
        self.resets, self.limit = rng, spec.horizon - 1

    def reset(self, law, active, challenged=False, forced=None):
        self.rng = Random(self.resets.getrandbits(64))
        sampled = self.rng.random() < (CHALLENGE_PRESSURE if challenged else ORDINARY_PRESSURE)
        self.low_recruitment = sampled if forced is None else forced
        self.survey = self.rng.uniform(.39, .49)
        self.pending = [False] * 5
        self.age = self.fast = self.recruits = 0
        self.early = self.refuge = self.late = False
        return self.observe(law, active)

    def cue(self, law, active):
        return 1 + int(active and law == "dynamics") + 2 * int(active and law == "actions")

    def observe(self, law, active):
        if active and law == "observation":
            return 1 + int(self.recruits % 4 < 2)
        return 1 + int(self.survey >= .48)

    def step(self, command, law, active):
        if active and law == "actions" and command in (FAST, DIVERT):
            command = DIVERT if command == FAST else FAST
        if active and law == "dynamics" and command == FAST:
            return self.observe(law, active), 0., True
        self.refuge |= self.pending.pop(0)
        nursery = False
        self.survey = .87 * self.survey + self.rng.uniform(.025, .11)
        self.recruits += self.rng.random() < self.survey
        if command == ROTATE:
            if self.age < 5:
                self.early = True
            elif self.age < 12:
                nursery = True
                self.survey = min(1., self.survey + .035)
            else:
                if self.early and self.low_recruitment and not self.refuge:
                    return self.observe(law, active), 0., True
                self.late = True
        self.pending.append(nursery)
        self.fast += command == FAST
        self.age += 1
        observation = self.observe(law, active)
        if self.age < self.limit:
            return observation, 0., False
        base = .281 + .034 * self.recruits / self.limit
        if active and law in ("dynamics", "objective"):
            value = base + .327 * self.early + .325 * self.late - .022 * self.refuge + .112 * min(3, self.fast)
        else:
            value = base + .234 * min(3, self.fast) + .04 * (self.early + self.late)
        return observation, min(1., value), True

    def close(self):
        pass


def policy(fallback, schedule):
    commands = tuple(schedule.get(age, KEEP) for age in range(HORIZON))
    return Controller(Representation(), fallback, {(value,): commands[::-1] for value in (1, 2)})


def reference(fallback):
    return policy(fallback, {})


def probe(fallback):
    return policy(fallback, {0: ROTATE, 15: ROTATE})


def witness(fallback, law):
    if law in ("dynamics", "objective", "aliased"):
        return policy(fallback, {0: ROTATE, 7: ROTATE, 15: ROTATE})
    command = DIVERT if law == "actions" else FAST
    return policy(fallback, {0: command, 7: command, 15: command})
