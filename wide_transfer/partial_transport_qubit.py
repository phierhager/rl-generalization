"""Prepare an unobserved qubit using rotations and delayed weak measurement feedback."""

from collections import deque
from math import cos, pi, sin, sqrt
from random import Random

from wide_transfer.typed_portfolio import NumericalTokens


HORIZON = 42
ROTATION = pi / 4
ROTATED = (0, 2, 1, 4, 3, 5)


class QubitPreparation:
    actions = tuple(range(6))

    def __init__(self, rng, spec):
        self.resets, self.cap = rng, spec.horizon - 1
        self.encoder = NumericalTokens((-1, 0), (1, 3))

    def read(self, regime, active, mark):
        masked = active and regime == "observation"
        result = (0 if self.age % 3 == 0 else -mark) if masked else mark
        self.public = result, min(3, len(self.pending))
        return self.encoder.read(self.public, revision=masked)

    def reset(self, regime, active):
        self.rng = Random(self.resets.getrandbits(64))
        theta = self.rng.uniform(-pi, pi)
        self.x, self.z = sin(theta), cos(theta)
        self.drift = self.rng.uniform(-.025, .025)
        self.age, self.pending = 0, deque()
        self.encoder.reset()
        return self.read(regime, active, 0)

    def measure(self, along_x, strength):
        parallel, perpendicular = (self.x, self.z) if along_x else (self.z, self.x)
        mark = 1 if self.rng.random() < (1 + strength * parallel) / 2 else -1
        normalizer = 1 + mark * strength * parallel
        parallel = (parallel + mark * strength) / normalizer
        perpendicular = perpendicular * sqrt(1 - strength ** 2) / normalizer
        self.x, self.z = (parallel, perpendicular) if along_x else (perpendicular, parallel)
        return mark

    def step(self, action, regime, active):
        command = ROTATED[action] if active and regime == "actions" else action
        altered = active and regime == "dynamics"
        angle = self.drift * (1.6 if altered else 1.)
        if command in (1, 2):
            angle += ROTATION * (1 if command == 1 else -1)
        self.x, self.z = .982 * (cos(angle) * self.x + sin(angle) * self.z), .998 * (cos(angle) * self.z - sin(angle) * self.x)
        self.age += 1
        if command in (3, 4):
            mark = self.measure(command == 4, .62 if altered else .85)
            self.pending.append((self.age + (4 if altered else 3), mark))
        mark = self.pending.popleft()[1] if self.pending and self.pending[0][0] <= self.age else 0
        reward = 0.
        if command == 5 and self.age >= 12:
            coordinate = self.x if active and regime == "objective" else self.z
            reward = float(self.rng.random() < (1 + coordinate) / 2)
        return self.read(regime, active, mark), reward, command == 5 or self.age >= self.cap

    def close(self):
        pass


class QubitWitness:
    def __init__(self, task, regime):
        self.task, self.regime = task, regime
        self.age, self.marks, self.commands = 0, [], None

    def action(self):
        readout, _ = self.task.public
        if readout:
            self.marks.append(-readout if self.regime == "observation" else readout)
        if self.age < 16:
            command = 3 if self.age in (1, 3, 5, 7, 9, 11) else 0
        else:
            if self.commands is None:
                negative = sum(self.marks) < 0
                positive_rotations = 2 if self.regime == "objective" else 0
                count = positive_rotations - 4 if negative else positive_rotations
                self.commands = deque([1 if count > 0 else 2] * abs(count) + [5])
            command = self.commands.popleft()
        self.age += 1
        return ROTATED.index(command) if self.regime == "actions" else command
