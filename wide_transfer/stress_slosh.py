"""Continuous carriage motion under an intermittently low slosh limit."""

from math import sin
from random import Random

from online_study.learning import Controller, Representation


HORIZON = 30
TRACK, SURGE, BALANCE, RESET = range(4)
ORDINARY_PRESSURE, CHALLENGE_PRESSURE = .005, .40


class Slosh:
    actions = tuple(range(4))
    features = 0

    def __init__(self, rng, spec):
        self.resets, self.limit = rng, spec.horizon - 1

    def reset(self, law, active, challenged=False, forced=None):
        self.rng = Random(self.resets.getrandbits(64))
        sampled = self.rng.random() < (CHALLENGE_PRESSURE if challenged else ORDINARY_PRESSURE)
        self.tolerance = .59 if (sampled if forced is None else forced) else 1.12
        self.phase = self.rng.uniform(0., 6.29)
        self.carriage, self.speed, self.energy = 0., .21, .04
        self.age = self.surge = 0
        self.launched = self.trimmed = self.transfer = False
        return self.observe(law, active)

    def cue(self, law, active):
        return 1 + int(active and law == "dynamics") + 2 * int(active and law == "actions")

    def observe(self, law, active):
        if active and law == "observation":
            return 1 + int(self.speed >= .22)
        return 1 + int(self.energy >= .2)

    def step(self, command, law, active):
        if active and law == "actions" and command in (SURGE, RESET):
            command = RESET if command == SURGE else SURGE
        if active and law == "dynamics" and command == SURGE:
            return self.observe(law, active), 0., True
        self.phase += self.rng.uniform(.14, .23)
        self.energy = max(0., self.energy * .986 + .002 * sin(self.phase))
        self.speed += .18 * ((.31 if command in (SURGE, BALANCE) else .20) - self.speed)
        self.carriage += self.speed
        if command == BALANCE:
            if self.age < 5:
                self.launched = True
                self.energy += .43
            elif self.age < 11:
                self.trimmed = True
                self.energy *= .27
            else:
                self.transfer = True
                self.energy += .37
            if active and law == "dynamics" and self.energy > self.tolerance:
                return self.observe(law, active), 0., True
        self.surge += command == SURGE
        self.age += 1
        observation = self.observe(law, active)
        if self.age < self.limit:
            return observation, 0., False
        base = .284 + .05 * self.carriage / self.limit
        if active and law in ("dynamics", "objective"):
            value = base + .324 * self.launched + .326 * self.transfer - .024 * self.trimmed + .12 * min(3, self.surge)
        else:
            value = base + .23 * min(3, self.surge) + .038 * (self.launched + self.transfer)
        return observation, min(1., value), True

    def close(self):
        pass


def policy(fallback, assignments):
    commands = tuple(assignments.get(age, TRACK) for age in range(HORIZON))
    return Controller(Representation(), fallback, {(cue,): commands[::-1] for cue in (1, 2)})


def reference(fallback):
    return policy(fallback, {})


def fragile(fallback):
    return policy(fallback, {0: BALANCE, 14: BALANCE})


def witness(fallback, law):
    if law in ("dynamics", "objective", "aliased"):
        return policy(fallback, {0: BALANCE, 7: BALANCE, 14: BALANCE})
    command = RESET if law == "actions" else SURGE
    return policy(fallback, {0: command, 7: command, 14: command})
