"""Hybrid dispatch with continuous storage, uncertain supply, and delayed reserve."""

from dataclasses import dataclass
from itertools import product
from math import pi, sin
from random import Random

import numpy as np

from wide_transfer.typed_portfolio import NumericalTokens


HORIZON, DT, GRID, RESERVE = 49, .20, .32, .28
POWER = tuple(index * .08 for index in range(-4, 5))
COMMANDS = tuple(product(POWER, (False, True)))
REMAP, DROPOUT = 5, .03
READY, START_DELAY, FUEL = -1, 2, 9
MAX_HEAT, SERVICE_TOLERANCE = 1.03, .023


@dataclass(frozen=True)
class Plant:
    charge: float
    heat: float
    relay: int
    fuel: int


def required_charge(law):
    return .52 if law == "objective" else .30


def process(plant, command, load, wind, law):
    power, start = command
    dispatched = plant.relay == 0 and plant.fuel > 0
    supplied = GRID + wind + power + (RESERVE if dispatched else 0.)
    charge = plant.charge - DT * power * (1. if power >= 0 else .88)
    ambient = .044 if law == "dynamics" else .021
    heat = .85 * plant.heat + .18 * (power / POWER[-1])**2 + ambient + (.012 if dispatched else 0.)
    relay = START_DELAY if start and plant.relay == READY else plant.relay
    relay = max(0, relay - 1) if relay >= 0 else READY
    following = Plant(charge, heat, relay, plant.fuel - int(dispatched))
    tripped = supplied < load - SERVICE_TOLERANCE or not 0 <= charge <= 1 or heat >= MAX_HEAT
    return following, tripped


class Microgrid:
    actions = tuple(range(len(COMMANDS)))

    def __init__(self, rng, spec):
        self.rng, self.floor = rng, spec.baseline
        lows = np.array((0., 0., -1., 0., 0., 0., 0.))
        highs = np.array((1., MAX_HEAT, START_DELAY, FUEL, 1., 1., HORIZON - 1))
        self.encoder = NumericalTokens(lows, highs)

    def variability(self, law, initial=False):
        if not initial:
            flip = (.12 if self.weather else .15) if law == "dynamics" else (.16 if self.weather else .24)
            if self.noise.random() < flip:
                self.weather = not self.weather
        angle = 2 * pi * self.elapsed / 19 + self.phase
        load_noise = .025 if law == "dynamics" else .016
        wind_noise = .035 if law == "dynamics" else .020
        self.load = .57 + .10 * sin(angle) + self.noise.uniform(-load_noise, load_noise)
        generation = .46 if self.weather else .18
        self.wind = generation + .075 * sin(angle + 1.3) + self.noise.uniform(-wind_noise, wind_noise)

    def read(self, law):
        hidden = law == "observation"
        plant = self.plant
        public = (plant.charge, 0. if hidden else plant.heat, -1 if hidden else plant.relay,
                  plant.fuel, self.load, self.wind, self.elapsed)
        return self.encoder.read(np.array(public), revision=hidden)

    def reset(self, regime, active):
        self.noise = Random(self.rng.getrandbits(64))
        self.payout = Random(self.rng.getrandbits(64))
        self.phase = self.rng.uniform(-pi, pi)
        self.weather = self.rng.random() < .65
        self.elapsed = 0
        self.plant = Plant(self.rng.uniform(.50, .76), self.rng.uniform(.14, .28), READY, FUEL)
        self.encoder.reset()
        law = regime if active else "stationary"
        self.variability(law, initial=True)
        return self.read(law)

    def step(self, command, regime, active):
        law = regime if active else "stationary"
        index = (command + REMAP) % len(COMMANDS) if law == "actions" else command
        self.plant, tripped = process(self.plant, COMMANDS[index], self.load, self.wind, law)
        self.elapsed += 1
        finished = self.elapsed == HORIZON - 1
        done = tripped or finished
        won = finished and not tripped and self.plant.charge >= required_charge(law)
        if won and law == "dynamics":
            won = self.payout.random() >= DROPOUT
        if not done:
            self.variability(law)
        return self.read(law), (1. if won else self.floor) if done else 0., done

    def close(self):
        pass


class DispatchWitness:
    def __init__(self, task, law):
        self.task, self.law = task, law

    def action(self):
        task, law = self.task, self.law
        left = HORIZON - 1 - task.elapsed
        terminal_charge = required_charge(law)
        target = max(.80, terminal_charge + .36) if left > 8 else terminal_charge + .08 + .036 * left
        choices = []
        for index, command in enumerate(COMMANDS):
            power, start = command
            if start and task.plant.relay != READY:
                continue
            result, tripped = process(task.plant, command, task.load, task.wind, law)
            if tripped:
                continue
            cost = (target - result.charge)**2 + .04 * result.heat + .022 * abs(power)
            if start:
                cost += .045 - .15 * max(0., .43 - result.charge)
                enough_time = left > START_DELAY
                shortfall = task.load > GRID + task.wind
                near_end_reserve = left <= 14 and result.charge < terminal_charge + min(.30, .033 * left)
                if enough_time and shortfall and (result.charge < .33 or near_end_reserve):
                    cost -= .09
            if left == 1 and result.charge < terminal_charge:
                cost += 1.
            choices.append((cost, index))
        selected = min(choices, default=(0., COMMANDS.index((0., False))))[1]
        return (selected - REMAP) % len(COMMANDS) if law == "actions" else selected
