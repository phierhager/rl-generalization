"""Delayed stochastic recall with interference between latent memory traces."""

from random import Random

from online_study.learning import Controller, Representation


HORIZON = 40
INTENSIVE = 3
QUIET = 4


class Recall:
    actions = tuple(range(QUIET + 1))
    features = 0

    def __init__(self, rng, spec):
        self.resets, self.limit = rng, spec.horizon - 1

    def reset(self, regime, active):
        self.rng = Random(self.resets.getrandbits(64))
        self.age, self.interference = 0, 0.
        self.memory = [self.rng.uniform(.14, .29) for _ in range(3)]
        baseline = self.rng.uniform(.976, .987)
        self.retention = baseline - .023 if active and regime in ("dynamics", "aliased") else baseline
        scanner = baseline if regime == "aliased" else self.retention
        self.reset_signal = int(scanner + self.rng.gauss(0., .004) < .970)
        return self.read(regime, active)

    def read(self, regime, active):
        if active and regime == "observation":
            return 0
        return 1 + min(range(3), key=self.memory.__getitem__)

    def step(self, action, regime, active):
        command = (action + 1) % INTENSIVE if active and regime == "actions" and action < INTENSIVE else action
        self.age += 1
        self.memory = [value * self.retention for value in self.memory]
        self.interference *= .970
        if command == INTENSIVE:
            if self.interference > .61 and active and regime in ("dynamics", "aliased"):
                return self.read(regime, active), 0., True
            self.interference += .97
            self.memory = [min(1., value + .23 + self.rng.uniform(-.02, .02)) for value in self.memory]
        elif command < INTENSIVE:
            amount = .26 + self.rng.uniform(-.04, .04)
            self.memory[command] += (1. - self.memory[command]) * amount
        else:
            self.interference *= .75
        if self.age < self.limit:
            return self.read(regime, active), 0., False
        grades = [sum(self.rng.random() < strength for _ in range(16)) / 16. for strength in self.memory]
        score = .60 * grades[2] + .20 * (grades[0] + grades[1]) if active and regime == "objective" else sum(grades) / 3.
        return self.read(regime, active), .25 + .75 * score, True

    def close(self):
        pass


def reference(fallback):
    return Controller(Representation(), fallback, {(key,): (0,) * HORIZON for key in range(4)})


def witness(fallback, regime):
    table = {(key,): (((key - 2) % INTENSIVE if regime == "actions" else key - 1),) * HORIZON for key in (1, 2, 3)}
    alternate = tuple((age % 3) for age in reversed(range(HORIZON)))
    table[(0,)] = alternate
    return Controller(Representation(), fallback, table)
