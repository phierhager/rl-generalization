"""Two-temperature curing with latent thickness and irreversible quality loss."""

from random import Random

from online_study.learning import Controller, Representation


HORIZON = 54
OVERLOAD = 4
SETPOINTS = (.28, .50, .66, .83, 1.40)


class Curing:
    actions = tuple(range(OVERLOAD + 1))
    features = 0

    def __init__(self, rng, spec):
        self.resets, self.limit = rng, spec.horizon - 1

    def reset(self, regime, active):
        self.rng = Random(self.resets.getrandbits(64))
        self.thickness = self.rng.uniform(.75, 1.30)
        self.surface, self.core = self.rng.uniform(.25, .39), self.rng.uniform(.25, .33)
        self.cure, self.damage, self.age = 0., 0., 0
        return self.read(regime, active)

    def read(self, regime, active):
        estimate = self.surface if active and regime == "observation" else self.core
        heat = 0 if estimate < .40 else 1 if estimate < .62 else 2
        return heat + 3 * int(self.cure >= .80)

    def step(self, action, regime, active):
        self.age += 1
        command = (action + 2) % OVERLOAD if active and regime == "actions" and action < OVERLOAD else action
        slow = active and regime == "dynamics"
        heat = SETPOINTS[command] + self.rng.gauss(0., .035)
        self.surface += (.10 if slow else .20) * (heat - self.surface)
        self.core += (.065 if slow else .115) * (self.surface - self.core) / self.thickness
        if command == OVERLOAD and self.surface > (.89 if self.thickness < .95 else .99):
            return self.read(regime, active), 0., True
        crosslink = .145 * max(0., self.core - .39)
        self.cure = min(1., self.cure + crosslink * (1. - .22 * self.cure))
        self.damage += .16 * max(0., self.surface - .81)
        if self.age < self.limit:
            return self.read(regime, active), 0., False
        score = self.cure - self.damage
        if active and regime == "objective":
            score = 1. - 1.4 * abs(self.cure - .85) - 1.5 * self.damage
        return self.read(regime, active), .25 + .75 * min(1., max(0., score)), True

    def close(self):
        pass


def reference(fallback):
    return Controller(Representation(), fallback, {(key,): ((2 if key == 0 else 1),) * HORIZON
                                                    for key in range(6)})


def witness(fallback, regime):
    commands = (3, 3, 3, 2, 2, 2) if regime == "objective" else (3, 3, 3, 2, 3, 2)
    if regime == "actions":
        commands = tuple((command - 2) % OVERLOAD for command in commands)
    return Controller(Representation(), fallback, {(key,): (command,) * HORIZON for key, command in enumerate(commands)})
