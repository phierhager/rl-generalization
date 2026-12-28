"""Continuous wound-web tension with latent adhesion and irreversible tearing."""

from math import sin
from random import Random

from online_study.learning import Controller, Representation


HORIZON = 28
CRUISE, ACCELERATE, DISTRIBUTE, RELIEVE = range(4)
DRIVES = (.23, .84, .41, .09)


class Web:
    actions = tuple(range(4))
    features = 0

    def __init__(self, rng, spec):
        self.resets, self.limit = rng, spec.horizon - 1

    def reset(self, regime, active):
        self.rng = Random(self.resets.getrandbits(64))
        self.adhesion = self.rng.uniform(.38, .42)
        self.phase = self.rng.uniform(0., 6.29)
        self.spool = self.web = self.tension = .16
        self.age = self.fast = self.spread = 0
        self.fabric = 0.
        return self.observe(regime, active)

    def load_limit(self, regime, active):
        return self.adhesion if active and regime == "dynamics" else self.adhesion + .56

    def cue(self, regime, active):
        # The small deflection test resolves the two adhesion bands.
        return 1 + int(self.load_limit(regime, active) < .5) + 2 * int(active and regime == "actions")

    def observe(self, regime, active):
        measured = self.spool if active and regime == "observation" else self.web
        return 1 + int(measured >= .21)

    def step(self, command, regime, active):
        if active and regime == "actions" and command in (ACCELERATE, RELIEVE):
            command = RELIEVE if command == ACCELERATE else ACCELERATE
        old = self.web
        self.phase += self.rng.uniform(.13, .21)
        self.spool += .47 * (DRIVES[command] - self.spool) + .008 * sin(self.phase)
        self.web += .39 * (self.spool - self.web) + .11 * (old - self.tension)
        self.tension += .51 * (.27 + .73 * (self.spool - old) - self.tension)
        load = self.tension + .27 * max(0., DRIVES[command] - old)
        if load > self.load_limit(regime, active):
            return self.observe(regime, active), 0., True
        self.fabric += self.web
        self.fast += command == ACCELERATE
        self.spread += command == DISTRIBUTE
        self.age += 1
        observation = self.observe(regime, active)
        if self.age < self.limit:
            return observation, 0., False
        reward = .32 + .11 * self.fabric / self.limit
        if active and regime in ("dynamics", "objective"):
            reward += .195 * min(3, self.spread) + .14 * min(3, self.fast)
        else:
            reward += .19 * min(3, self.fast) + .063 * min(3, self.spread)
        return observation, min(1., reward), True

    def close(self):
        pass


def policy(fallback, command, ages):
    commands = tuple(command if age in ages else CRUISE for age in range(HORIZON))
    return Controller(Representation(), fallback, {(key,): commands[::-1] for key in (1, 2)})


def reference(fallback):
    return policy(fallback, CRUISE, ())


def incumbent(fallback):
    return policy(fallback, ACCELERATE, (0, 6, 13))


def witness(fallback, law):
    command = DISTRIBUTE if law in ("dynamics", "aliased", "objective") else RELIEVE if law == "actions" else ACCELERATE
    return policy(fallback, command, (0, 6, 13))
