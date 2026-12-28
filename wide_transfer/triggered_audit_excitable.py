"""Controlled pulses in a stochastic excitable circuit with delayed actuation."""

from random import Random

from online_study.learning import Controller, Representation


HORIZON = 54
DRIVE = (0., .20, .40, .65, .90, 1.20, 1.85)
OVERDRIVE = 6


def command_id(command, regime):
    return (command - 2) % OVERDRIVE if regime == "actions" else command


class ExcitableCircuit:
    actions = tuple(range(len(DRIVE)))
    features = 0

    def __init__(self, rng, spec):
        self.resets, self.limit = rng, spec.horizon - 1

    def read(self, regime, active):
        phase = 0 if self.voltage < -.60 else 2 if self.voltage > .65 else 1
        recovering = self.slow > .44 if not (active and regime == "observation") else False
        return phase + 3 * int(recovering)

    def reset(self, regime, active):
        self.rng = Random(self.resets.getrandbits(64))
        self.voltage = self.rng.uniform(-1.20, .30)
        self.slow = self.rng.uniform(-.20, .38)
        self.drive, self.count, self.late, self.age = 0., 0, 0, 0
        return self.read(regime, active)

    def step(self, action, regime, active):
        command = (action + 2) % OVERDRIVE if active and regime == "actions" and action < OVERDRIVE else action
        noisy = active and regime == "dynamics"
        self.drive += (.31 if noisy else .53) * (DRIVE[command] - self.drive)
        voltage, slow = self.voltage, self.slow
        self.voltage = voltage + .18 * (voltage - voltage ** 3 / 3 - slow + self.drive + self.rng.uniform(-.20, .20))
        self.slow = slow + .18 * (.20 if noisy else .34) * (voltage + .72 - .67 * slow)
        self.age += 1
        if command == OVERDRIVE and (slow > .33 or abs(voltage) > 1.75):
            return self.read(regime, active), 0., True
        if voltage < .90 <= self.voltage:
            self.count += 1
            self.late += self.age >= self.limit // 2
        changed = active and regime == "objective"
        achieved = self.count if not changed else min(self.count, 1) + min(self.late, 1)
        pay = .25 + .75 * min(1., achieved / 2)
        done = achieved >= 2 or self.age >= self.limit
        return self.read(regime, active), pay if done else 0., done

    def close(self):
        pass


def reference(fallback):
    command = (3, 3, 0, 0, 0, 0)
    return Controller(Representation(), fallback, {(key,): (action,) * HORIZON for key, action in enumerate(command)})


def witness(fallback, regime):
    command = (5, 4, 0, 1, 0, 0) if regime != "observation" else (4, 4, 0, 0, 0, 0)
    return Controller(Representation(), fallback, {(key,): (command_id(action, regime),) * HORIZON
                                                     for key, action in enumerate(command)})
