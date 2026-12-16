"""Stochastic Duffing switching with a delayed actuator and an irreversible yield boundary."""

from random import Random

from wide_transfer.typed_portfolio import NumericalTokens


HORIZON = 57
DT = .12
COMMANDS = (-1.2, -.8, -.4, 0., .4, .8, 1.2)
TARGET = .96


class BistableActuator:
    actions = tuple(range(len(COMMANDS)))

    def __init__(self, rng, spec):
        self.resets, self.cap = rng, spec.horizon - 1
        self.encoder = NumericalTokens((-1.5, -2.0), (1.5, 2.0))

    def read(self, regime, active):
        masked = active and regime == "observation"
        self.public = (self.position, 0. if masked else self.velocity)
        return self.encoder.read(self.public, revision=masked)

    def reset(self, regime, active):
        self.rng = Random(self.resets.getrandbits(64))
        self.position = self.rng.uniform(-.48, .48)
        self.velocity = self.rng.uniform(-.18, .18)
        self.gain = self.rng.uniform(.89, 1.11)
        self.disturbance = self.rng.uniform(-.10, .10)
        self.drive, self.age, self.dwell = 0., 0, 0
        self.encoder.reset()
        return self.read(regime, active)

    def step(self, action, regime, active):
        effort = COMMANDS[action] * (-1. if active and regime == "actions" else 1.)
        altered = active and regime == "dynamics"
        self.drive += (.34 if altered else .58) * (effort - self.drive)
        self.disturbance = .86 * self.disturbance + self.rng.uniform(-.085, .085)
        spring = (1.45 if altered else 1.) * (self.position - self.position ** 3)
        self.velocity += DT * (spring - .34 * self.velocity + self.gain * self.drive + self.disturbance)
        self.position += DT * self.velocity
        self.age += 1
        target = -TARGET if active and regime == "objective" else TARGET
        settled = abs(self.position - target) <= .12 and abs(self.velocity) <= .22
        self.dwell = self.dwell + 1 if settled else 0
        yielded = abs(self.position) >= 1.48
        success = self.dwell >= 5 and not yielded
        return self.read(regime, active), float(success), success or yielded or self.age >= self.cap

    def close(self):
        pass


class BistableWitness:
    def __init__(self, task, regime):
        self.task, self.regime, self.previous = task, regime, None

    def action(self):
        position, velocity = self.task.public
        if self.previous is not None and self.regime == "observation":
            velocity = (position - self.previous) / DT
        self.previous = position
        target = -TARGET if self.regime == "objective" else TARGET
        control = 2.2 * (target - position) - 2.4 * velocity - (position - position ** 3)
        if self.regime == "actions":
            control = -control
        return min(range(len(COMMANDS)), key=lambda action: abs(COMMANDS[action] - control))
