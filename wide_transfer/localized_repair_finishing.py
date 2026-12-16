"""Continuous material finishing with latent stress left by rapid passes."""

from random import Random

from online_study.learning import Controller, Representation


HORIZON = 55
RAPID = 4
FEED = (.32, .15, .58, .80)


class Finishing:
    actions = tuple(range(RAPID + 1))
    features = 0

    def __init__(self, rng, spec):
        self.resets, self.limit = rng, spec.horizon - 1

    def reset(self, regime, active):
        self.rng = Random(self.resets.getrandbits(64))
        self.age, self.stress, self.removed = 0, 0., 0.
        self.load = self.rng.uniform(.14, .22)
        self.feed_gain = self.rng.uniform(.91, 1.08)
        return self.read(regime, active)

    def read(self, regime, active):
        if active and regime == "observation":
            return 0
        return 1 if self.load < .24 else 2 if self.load >= .57 else 0

    def step(self, action, regime, active):
        self.age += 1
        command = (action + 1) % RAPID if active and regime == "actions" and action < RAPID else action
        self.stress *= .992
        if command == RAPID:
            if self.stress > 1.45 and active and regime == "dynamics":
                return self.read(regime, active), 0., True
            self.stress += 1.
            self.removed += .155
            feed = .98
        else:
            feed = FEED[command]
        self.load += .24 * (feed + self.rng.gauss(0., .025) - self.load)
        self.removed += .024 * max(0., self.load) * self.feed_gain
        if self.age < self.limit:
            return self.read(regime, active), 0., False
        quality = self.removed
        if active and regime == "objective":
            quality = .85 * self.removed + .15 * (1. - abs(self.load - .58))
        return self.read(regime, active), .25 + .75 * min(1., max(0., quality)), True

    def close(self):
        pass


def reference(fallback):
    return Controller(Representation(), fallback, {(key,): (0,) * HORIZON for key in range(3)})


def witness(fallback, regime):
    command = 2 if regime == "actions" else 3
    return Controller(Representation(), fallback, {(key,): (command,) * HORIZON for key in range(3)})
