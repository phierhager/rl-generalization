"""Repeated first-price procurement with censored rivals and a hard escrow limit."""

from random import Random

from online_study.learning import Controller, Representation


HORIZON = 24
LOTS = 20
CREDIT = 4
BIDS = (0., .10, .18, .26, .40)


class Procurement:
    actions = tuple(range(CREDIT + 1))
    features = 0

    def __init__(self, rng, spec):
        self.resets = rng

    def new_lot(self, regime, active):
        volatile = active and regime == "dynamics"
        if self.rng.random() < (.27 if volatile else .14):
            self.demand ^= 1
        self.category = self.rng.getrandbits(1)
        base = .06 + .09 * self.demand + (.04 if volatile else 0.)
        self.competing_bid = max(.03, base + self.rng.uniform(-.035, .09))
        self.mark = int(self.demand == (self.rng.random() >= .25))
        self.quality = self.rng.random() >= (.16 + .10 * self.demand)

    def read(self, regime, active):
        signal = 0 if active and regime == "observation" else self.mark
        coarse_cash = 0 if self.cash < .18 else 1 if self.cash < .50 else 2
        return 3 * (2 * self.category + signal) + coarse_cash

    def reset(self, regime, active):
        self.rng = Random(self.resets.getrandbits(64))
        self.demand = self.rng.getrandbits(1)
        self.cash, self.round, self.count, self.asset = 1.30, 0, [0, 0], 0.
        self.new_lot(regime, active)
        return self.read(regime, active)

    def step(self, action, regime, active):
        command = (action + 2) % CREDIT if active and regime == "actions" and action < CREDIT else action
        bid = BIDS[command]
        if bid >= self.competing_bid:
            if command == CREDIT and bid > self.cash + 1e-12:
                return self.read(regime, active), 0., True
            if bid <= self.cash + 1e-12:
                self.cash -= bid
                self.asset += .24 if self.quality else .07
                if self.quality:
                    self.count[self.category] += 1
        self.round += 1
        if self.round == LOTS:
            bonus = .18 * min(self.count[0], self.count[1])
            if active and regime == "objective":
                bonus = .16 * self.count[1]
            surplus = self.asset + bonus - (1.30 - self.cash)
            return self.read(regime, active), .25 + .75 * max(0., min(1., surplus / 2.)), True
        self.new_lot(regime, active)
        return self.read(regime, active), 0., False

    def close(self):
        pass


def reference(fallback):
    commands = {3 * (2 * category + mark) + cash: 1 if mark == 0 or cash == 0 else 2
                for category in range(2) for mark in range(2) for cash in range(3)}
    return Controller(Representation(), fallback, {(key,): (command,) * HORIZON for key, command in commands.items()})


def witness(fallback, regime):
    commands = {}
    for category in range(2):
        for mark in range(2):
            for cash in range(3):
                command = 0 if regime == "objective" and category == 0 else (1 if cash == 0 else 2 + mark)
                if regime == "actions":
                    command = (command - 2) % CREDIT
                commands[3 * (2 * category + mark) + cash] = command
    return Controller(Representation(), fallback, {(key,): (command,) * HORIZON for key, command in commands.items()})
