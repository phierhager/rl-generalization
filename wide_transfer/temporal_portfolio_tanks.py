"""Nonlinear coupled-tank regulation based on the quadruple-tank process."""

from itertools import product
from math import sqrt
from random import Random

import numpy as np

from wide_transfer.typed_portfolio import NumericalTokens


HORIZON = 81
DT = .5
DRAINS = (.10, .12, .10, .08)
SPLIT = (.70, .65)
VOLUMES = (.055, .095, .135, .175, .215)
COMMANDS = tuple(product(VOLUMES, repeat=2))
NOMINAL = (.135, .135)
CHANGED_GOAL = (.175, .095)
SPILL = 3.6
DWELL = 5
TOLERANCE = .12
PAYOUT_DROPOUT = .03


def steady(pumps):
    first, second = pumps
    left, right = SPLIT
    f3, f4 = (1 - right) * second, (1 - left) * first
    return ((left * first + f3)**2 / DRAINS[0]**2, (right * second + f4)**2 / DRAINS[1]**2,
            f3**2 / DRAINS[2]**2, f4**2 / DRAINS[3]**2)


def flows(state, pumps):
    q1, q2, q3, q4 = (drain * sqrt(max(level, 0.)) for drain, level in zip(DRAINS, state, strict=True))
    first, second = pumps
    left, right = SPLIT
    return (left * first + q3 - q1, right * second + q4 - q2,
            (1 - right) * second - q3, (1 - left) * first - q4)


def evolution(state, pumps):
    def offset(derivatives, step):
        return tuple(level + step * direction for level, direction in zip(state, derivatives, strict=True))

    first = flows(state, pumps)
    second = flows(offset(first, DT / 2), pumps)
    third = flows(offset(second, DT / 2), pumps)
    fourth = flows(offset(third, DT), pumps)
    return tuple(max(0., base + DT * (a + 2 * b + 2 * c + d) / 6)
                 for base, a, b, c, d in zip(state, first, second, third, fourth, strict=True))


def target(law):
    return steady(CHANGED_GOAL if law == "objective" else NOMINAL)


class Tanks:
    actions = tuple(range(len(COMMANDS)))

    def __init__(self, rng, spec):
        self.rng, self.floor = rng, spec.baseline
        self.encoder = NumericalTokens(np.zeros(4), np.full(4, SPILL))

    def read(self, law):
        levels = tuple(self.levels[:2]) + (-1., -1.) if law == "observation" else self.levels
        return self.encoder.read(levels, revision=law == "observation")

    def reset(self, regime, active):
        self.levels = tuple(value * self.rng.uniform(.55, 1.45) for value in steady(NOMINAL))
        self.noise = Random(self.rng.getrandbits(64))
        self.steps = self.near = 0
        self.law = regime if active else "stationary"
        self.encoder.reset()
        return self.read(self.law)

    def step(self, command, regime, active):
        law = regime if active else "stationary"
        pumps = COMMANDS[command]
        if law == "actions":
            pumps = pumps[::-1]
        if law == "dynamics":
            pumps = tuple(value * self.noise.uniform(.85, 1.15) for value in pumps)
        self.levels = evolution(self.levels, pumps)
        self.steps += 1
        if law != self.law:
            self.near = 0
            self.law = law
        nearby = all(abs(level - desired) <= TOLERANCE for level, desired in zip(self.levels[:2], target(law)[:2], strict=True))
        self.near = self.near + 1 if nearby else 0
        spill = max(self.levels) >= SPILL
        done = spill or self.steps >= HORIZON - 1
        won = done and not spill and self.near >= DWELL and (law != "dynamics" or self.noise.random() >= PAYOUT_DROPOUT)
        return self.read(law), (1. if won else self.floor) if done else 0., done

    def close(self):
        pass


class TankWitness:
    def __init__(self, task, regime):
        self.task, self.regime = task, regime
        self.desired = target(regime)

    def action(self):
        levels = self.task.levels
        drains = [coefficient * sqrt(level) for coefficient, level in zip(DRAINS, levels, strict=True)]
        changes = [.55 * (goal - level) for goal, level in zip(self.desired[:2], levels[:2], strict=True)]
        wanted = tuple((rate + downstream - upstream) / split for rate, downstream, upstream, split in
                       zip(changes, drains[:2], drains[2:], SPLIT, strict=True))
        volumes = tuple(min(VOLUMES, key=lambda value: abs(value - request)) for request in wanted)
        return COMMANDS.index(volumes[::-1] if self.regime == "actions" else volumes)
