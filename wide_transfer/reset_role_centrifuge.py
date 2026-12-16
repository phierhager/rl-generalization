"""Continuous phase separation with a latent fluid band and irreversible purging."""

from random import Random

from online_study.learning import Controller, Representation


HORIZON = 46
PURGE = 4
ROTATION = (.38, .23, .60, .82)


class Centrifuge:
    actions = tuple(range(PURGE + 1))
    features = 0

    def __init__(self, rng, spec):
        self.resets, self.limit = rng, spec.horizon - 1

    def reset(self, regime, active):
        self.rng = Random(self.resets.getrandbits(64))
        self.age, self.recovered, self.outflow = 0, 0., 0.
        self.speed, self.concentration = self.rng.uniform(.18, .25), self.rng.uniform(.15, .26)
        self.viscosity = self.rng.uniform(.85, 1.10)
        changed = active and regime in ("dynamics", "aliased")
        self.seal = .57 if changed else .91
        scanner = .91 if regime == "aliased" else self.seal
        self.reset_signal = int(scanner + self.rng.gauss(0., .08) < .74)
        return self.read(regime, active)

    def read(self, regime, active):
        if active and regime == "observation":
            return 0
        return 1 + int(self.speed > .62) + 2 * int(self.concentration > .48)

    def step(self, action, regime, active):
        command = (action + 1) % PURGE if active and regime == "actions" and action < PURGE else action
        self.age += 1
        target = .88 if command == PURGE else ROTATION[command]
        self.speed += .18 * (target + self.rng.gauss(0., .018) - self.speed)
        self.outflow *= .85
        if command == PURGE:
            if self.outflow > .14 and self.speed + .08 * self.viscosity > self.seal:
                return self.read(regime, active), 0., True
            self.outflow += .80
            self.recovered += .145 + .12 * self.concentration
            self.concentration *= .33
        desired = min(1., self.viscosity * self.speed)
        self.concentration += .20 * (desired - self.concentration)
        self.recovered += .024 * self.concentration
        if self.age < self.limit:
            return self.read(regime, active), 0., False
        product = .85 * self.recovered + .15 * self.concentration if active and regime == "objective" else self.recovered
        return self.read(regime, active), .25 + .75 * min(1., product), True

    def close(self):
        pass


def reference(fallback):
    return Controller(Representation(), fallback, {(key,): (0,) * HORIZON for key in range(5)})


def witness(fallback, regime):
    high = 2 if regime == "actions" else 3
    plan = tuple(PURGE if age in (10, 22, 34) and regime not in ("dynamics", "aliased") else high for age in range(HORIZON))
    return Controller(Representation(), fallback, {(key,): plan[::-1] for key in range(5)})
