"""Configure persistent tooling for a staged assembly with latent compatibility."""

from random import Random

from online_study.learning import Controller, Representation


HORIZON = 46
STAGE_ENDS = (12, 24, HORIZON - 1)
UNCHECKED = 4


class Assembly:
    actions = tuple(range(UNCHECKED + 1))
    features = 0

    def __init__(self, rng, spec):
        self.resets = rng

    def prepare(self, regime, active):
        coupling = .80 if active and regime == "dynamics" else .60
        self.recipe = self.batch if self.rng.random() < coupling else self.rng.getrandbits(1)
        reliability = .74 if active and regime == "dynamics" else .88
        self.mark = self.recipe ^ int(self.rng.random() > reliability)
        self.tool = None

    def reset(self, regime, active):
        self.rng = Random(self.resets.getrandbits(64))
        self.batch = self.rng.getrandbits(1)
        self.age, self.stage = 0, 0
        self.credits = []
        self.prepare(regime, active)
        return self.read(regime, active)

    def read(self, regime, active):
        mark = 2 if active and regime == "observation" else self.mark
        return self.stage * 3 + mark

    def step(self, action, regime, active):
        self.age += 1
        command = (action + 2) % UNCHECKED if active and regime == "actions" and action < UNCHECKED else action
        if command in (1, 2):
            self.tool = command - 1
        elif command == 3:
            self.tool = None
        elif command == UNCHECKED:
            self.tool = 2

        done = self.age == STAGE_ENDS[-1]
        if self.age == STAGE_ENDS[self.stage]:
            if self.tool == 2 and self.mark != self.recipe:
                return self.read(regime, active), 0., True
            credit = .37 if self.tool is None else 1. if self.tool in (self.recipe, 2) else .12
            self.credits.append(credit)
            if not done:
                self.stage += 1
                self.prepare(regime, active)
        if not done:
            return self.read(regime, active), 0., False
        throughput = sum(self.credits) / len(self.credits)
        complement = min(self.credits)
        quality = (.5 * throughput + .5 * complement) if active and regime == "objective" else (.82 * throughput + .18 * complement)
        return self.read(regime, active), .25 + .75 * quality, True

    def close(self):
        pass


def reference(fallback):
    return Controller(Representation(), fallback, {(key,): (0,) * HORIZON for key in range(9)})


def witness(fallback, regime):
    commands = {key: key % 3 + 1 if key % 3 < 2 else 1 for key in range(9)}
    if regime == "actions":
        commands = {key: (command - 2) % UNCHECKED for key, command in commands.items()}
    return Controller(Representation(), fallback, {(key,): (command,) * HORIZON for key, command in commands.items()})
