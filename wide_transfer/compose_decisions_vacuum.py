"""Continuous pumping with seal failures visible only after repeated boosts."""

from random import Random

from online_study.learning import Controller, Representation


HORIZON = 52
BOOST = 4
DRIVES = (.10, .34, .57, .82, 1.)


class Vacuum:
    actions = tuple(range(BOOST + 1))
    features = 0

    def __init__(self, rng, spec):
        self.resets, self.limit = rng, spec.horizon - 1

    def reset(self, regime, active):
        self.rng = Random(self.resets.getrandbits(64))
        self.age, self.boosts = 0, 0
        self.drawdown, self.extracted = self.rng.uniform(.09, .21), 0.
        self.conductance = self.rng.uniform(.85, 1.12)
        return self.read(regime, active)

    def read(self, regime, active):
        if active and regime == "observation":
            return 0
        return 0 if self.drawdown < .23 else 1 if self.drawdown < .56 else 2

    def step(self, action, regime, active):
        self.age += 1
        command = (action + 2) % BOOST if active and regime == "actions" and action < BOOST else action
        boosted = command == BOOST
        self.boosts += int(boosted)
        if self.boosts >= 2 and boosted and active and regime == "dynamics":
            return self.read(regime, active), 0., True
        target = DRIVES[command] + self.rng.gauss(0., .032)
        self.drawdown += .21 * (target - self.drawdown)
        flow = .032 * self.conductance * max(0., self.drawdown) * (1.12 - .30 * min(1., self.extracted))
        self.extracted += flow + (.13 if boosted else 0.)
        if self.age < self.limit:
            return self.read(regime, active), 0., False
        score = self.extracted
        if active and regime == "objective":
            score = .85 * self.extracted + .15 * self.drawdown
        return self.read(regime, active), .25 + .75 * min(1., max(0., score)), True

    def close(self):
        pass


def reference(fallback):
    return Controller(Representation(), fallback, {(key,): (1,) * HORIZON for key in range(3)})


def witness(fallback, regime):
    command = (3 - 2) % BOOST if regime == "actions" else 3
    return Controller(Representation(), fallback, {(key,): (command,) * HORIZON for key in range(3)})
