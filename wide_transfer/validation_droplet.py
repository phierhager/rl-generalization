"""Continuous charged-droplet transfer with a rare low breakup threshold."""

from math import sin
from random import Random

from online_study.learning import Controller, Representation


HORIZON = 30
STEADY, THROW, PULSE, VEER = range(4)
ORDINARY_PRESSURE, CHALLENGE_PRESSURE = .007, .50
DYNAMICS_CEILING = .288 + .032 + .322 + .328


class Droplet:
    actions = tuple(range(4))
    features = 0

    def __init__(self, rng, spec):
        self.resets, self.limit = rng, spec.horizon - 1

    def reset(self, law, active, challenged=False, forced=None):
        self.rng = Random(self.resets.getrandbits(64))
        sampled = self.rng.random() < (CHALLENGE_PRESSURE if challenged else ORDINARY_PRESSURE)
        self.breakup = .58 if (sampled if forced is None else forced) else 1.12
        self.phase = self.rng.uniform(0., 6.29)
        self.charge, self.strain = .025, .03
        self.distance = 0.
        self.age = self.throws = 0
        self.launched = self.grounded = self.captured = False
        return self.observe(law, active)

    def cue(self, law, active):
        return 1 + int(active and law == "dynamics") + 2 * int(active and law == "actions")

    def observe(self, law, active):
        measured = self.strain if active and law == "observation" else self.charge
        return 1 + int(measured >= .19)

    def step(self, command, law, active):
        if active and law == "actions" and command in (THROW, VEER):
            command = VEER if command == THROW else THROW
        if active and law == "dynamics" and command == THROW:
            return self.observe(law, active), 0., True
        self.phase += self.rng.uniform(.25, .33)
        self.charge = max(0., .985 * self.charge + .0018 * sin(self.phase))
        self.strain += .19 * (self.charge - self.strain)
        self.distance += min(.39, .18 + .24 * self.strain)
        if command == PULSE:
            if self.age < 5:
                self.charge += .40
                self.launched = True
            elif self.age < 11:
                self.charge *= .27
                self.grounded = True
            else:
                self.charge += .365
                self.captured = True
            if self.charge > self.breakup:
                return self.observe(law, active), 0., True
        self.throws += command == THROW
        self.age += 1
        observation = self.observe(law, active)
        if self.age < self.limit:
            return observation, 0., False
        base = .288 + .032 * self.distance / (.39 * self.limit)
        if active and law in ("dynamics", "objective"):
            value = base + .322 * self.launched + .328 * self.captured - .018 * self.grounded + .108 * min(3, self.throws)
        else:
            value = base + .232 * min(3, self.throws) + .04 * (self.launched + self.captured)
        return observation, min(1., value), True

    def close(self):
        pass


def policy(fallback, schedule):
    commands = tuple(schedule.get(age, STEADY) for age in range(HORIZON))
    return Controller(Representation(), fallback, {(value,): commands[::-1] for value in (1, 2)})


def reference(fallback):
    return policy(fallback, {})


def probe(fallback):
    return policy(fallback, {0: PULSE, 14: PULSE})


def witness(fallback, law):
    if law in ("dynamics", "objective", "aliased"):
        return policy(fallback, {0: PULSE, 7: PULSE, 14: PULSE})
    command = VEER if law == "actions" else THROW
    return policy(fallback, {0: command, 7: command, 14: command})
