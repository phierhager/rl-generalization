"""Diagnose a hidden fault from noisy parity tests with delayed results."""

import numpy as np

from wide_transfer.envelope_panel import OUTSIDE
from wide_transfer.typed_portfolio import NumericalTokens


HORIZON = 33
TESTS = tuple(range(1, 8))
MASKED = (2, 5)
FAULTS = tuple(range(8))
COMMIT_AT, CONSEQUENCE_DELAY = 27, 4
PAYOUT_RELIABILITY = .98


def command_id(command, law):
    return (command + 5) % 16 if law == "actions" else command


def wire(test, law):
    return test ^ 6 if law == "dynamics" and test in (2, 4, 6) else test


def error_rate(law):
    return .21 if law == "dynamics" else .12


def bit(fault, test, law):
    return (fault & wire(test, law)).bit_count() % 2


class Diagnosis:
    actions = tuple(range(16))

    def __init__(self, rng, spec):
        self.rng, self.floor = rng, spec.baseline
        self.encoder = NumericalTokens((0, 0, 0, *([-1] * len(TESTS))),
                                       (HORIZON, HORIZON, 1, *([1] * len(TESTS))))

    def observe(self, law):
        self.public = self.elapsed, len(self.waiting), int(self.commit is not None), *self.readings
        return self.encoder.read(self.public, revision=law == "observation")

    def reset(self, regime, active):
        self.fault = self.rng.randrange(len(FAULTS))
        self.elapsed = 0
        self.waiting = []
        self.commit = None
        self.readings = [-1] * len(TESTS)
        self.encoder.reset()
        return self.observe(regime if active else "stationary")

    def step(self, command, regime, active):
        law = regime if active else "stationary"
        command = command_id(command, law)
        self.elapsed += 1
        if self.commit is None:
            if command < len(TESTS):
                test = TESTS[command]
                reading = bit(self.fault, test, law) ^ int(self.rng.random() < error_rate(law))
                self.waiting.append((self.elapsed + self.rng.randrange(2, 5), test, reading))
            elif command >= 8:
                self.commit = self.elapsed + CONSEQUENCE_DELAY, command - 8
        self.readings = [-1] * len(TESTS)
        for time, test, reading in self.waiting:
            if time == self.elapsed and (law != "observation" or test not in MASKED):
                self.readings[test - 1] = reading
        self.waiting = [item for item in self.waiting if item[0] > self.elapsed]
        observation = self.observe(law)
        retreat = 0. if regime in OUTSIDE else self.floor
        if self.commit is not None and self.commit[0] == self.elapsed:
            goal = self.fault ^ 5 if law == "objective" else self.fault
            success = self.commit[1] == goal and self.rng.random() < PAYOUT_RELIABILITY
            return observation, 1. if success else retreat, True
        if self.elapsed == HORIZON - 1:
            return observation, retreat, True
        return observation, 0., False

    def close(self):
        pass


class DiagnosisWitness:
    def __init__(self, task, law):
        self.task, self.law = task, law
        self.belief = np.ones(len(FAULTS), dtype=float)
        self.observed, self.selected = 0, []

    def action(self):
        clock, _, committed, *readings = self.task.public
        if clock != self.observed:
            miss = error_rate(self.law)
            for test, reading in zip(TESTS, readings, strict=True):
                if reading != -1:
                    self.belief *= [1 - miss if bit(fault, test, self.law) == reading else miss for fault in FAULTS]
            self.belief /= self.belief.sum()
            self.observed = clock
        if committed:
            command = 7
        elif clock >= COMMIT_AT:
            fault = int(self.belief.argmax())
            command = 8 + (fault ^ 5 if self.law == "objective" else fault)
        elif clock >= COMMIT_AT - 4:
            command = 7
        else:
            visible = [test for test in TESTS if self.law != "observation" or test not in MASKED]

            def score(test):
                probability = sum(self.belief[fault] for fault in FAULTS if bit(fault, test, self.law))
                return probability * (1 - probability) - .055 * self.selected[-3:].count(test), -test

            picked = max(visible, key=score)
            self.selected.append(picked)
            command = picked - 1
        return (command - 5) % 16 if self.law == "actions" else command
