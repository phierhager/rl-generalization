"""Synchronize a forced Lorenz system with a separately evolving chaotic target."""

from functools import cache
from itertools import product

import numpy as np

from wide_transfer.envelope_panel import OUTSIDE
from wide_transfer.typed_portfolio import NumericalTokens


HORIZON, STEP, DWELL = 73, .025, 18
BASE_SIGMA, BASE_RHO, BETA = 10., 28., 8 / 3
FORCES = 32 * np.array([(0, 0, 0), *np.eye(3), *(-np.eye(3)), *product((-1, 1), repeat=3)], dtype=float)
MIX = np.array([[.85, .2, -.15], [-.25, .9, .10], [.15, .25, 1.1]])


def drift(state, sigma, rho):
    x, y, z = np.moveaxis(state, -1, 0)
    return np.stack((sigma * (y - x), x * (rho - z) - y, x * y - BETA * z), axis=-1)


def integrate(state, force, sigma, rho):
    first = drift(state, sigma, rho) + force
    return state + STEP * (drift(state + STEP * first / 2, sigma, rho) + force)


def parameters(law):
    return (12., 31., FORCES @ MIX.T) if law == "dynamics" else (BASE_SIGMA, BASE_RHO, FORCES)


def goal(state, law):
    return state * (-1, -1, 1) if law == "objective" else state


@cache
def reset_attractor():
    target = np.array((3., -5., 24.))
    states = []
    for step in range(5000):
        target = integrate(target, 0., BASE_SIGMA, BASE_RHO)
        if step >= 904:
            states.append(target)
    return tuple(states)


class Synchronization:
    actions = tuple(range(len(FORCES)))

    def __init__(self, rng, spec):
        self.rng, self.floor = rng, spec.baseline
        self.encoder = NumericalTokens((-25, -30, 0, -25, -30, 0), (25, 30, 50, 25, 30, 50))

    def observe(self, law):
        self.public = np.r_[self.plant, self.target]
        if law == "observation":
            self.public[[1, 4]] = 0.
        return self.encoder.read(self.public, revision=law == "observation")

    def reset(self, regime, active):
        self.encoder.reset()
        self.elapsed, self.errors = 0, []
        self.target = self.rng.choice(reset_attractor())
        self.plant = self.target + [self.rng.uniform(-7, 7) for _ in range(3)]
        return self.observe(regime if active else "stationary")

    def step(self, command, regime, active):
        law = regime if active else "stationary"
        if law == "actions":
            command = (command + 7) % len(FORCES)
        sigma, rho, forces = parameters(law)
        self.target = integrate(self.target, 0., BASE_SIGMA, BASE_RHO)
        self.plant = integrate(self.plant, forces[command], sigma, rho)
        self.plant += [self.rng.uniform(-.055, .055) for _ in range(3)]
        self.elapsed += 1
        error = np.linalg.norm(self.plant - goal(self.target, law))
        self.errors.append(float(error**2))
        observation = self.observe(law)
        retreat = 0. if regime in OUTSIDE else self.floor
        if np.max(np.abs(self.plant)) > 58.:
            return observation, retreat, True
        if self.elapsed == HORIZON - 1:
            rms = float(np.sqrt(np.mean(self.errors[-DWELL:])))
            gain = float(np.clip((2.4 - rms) / 1.95, 0., 1.))
            return observation, retreat + (1. - retreat) * gain, True
        return observation, 0., False

    def close(self):
        pass


class SynchronizationWitness:
    def __init__(self, task, law):
        self.task, self.law = task, law
        self.previous, self.force = None, np.zeros(3)

    def action(self):
        states = self.task.public.copy().reshape(2, 3)
        sigma, rho, forces = parameters(self.law)
        if self.law == "observation":
            if self.previous is None:
                states[:, 1] = states[:, 0]
            else:
                du = (states[:, 0] - self.previous) / STEP - (self.force[0], 0.)
                states[:, 1] = states[:, 0] + du / (sigma, BASE_SIGMA)
        self.previous = states[:, 0].copy()
        plant, target = states
        objective = goal(integrate(target, 0., BASE_SIGMA, BASE_RHO), self.law)
        following = integrate(plant, forces, sigma, rho)
        distance = np.square(following - objective).sum(axis=1)
        action = int(np.argmin(distance))
        self.force = forces[action]
        return (action - 7) % len(FORCES) if self.law == "actions" else action
