"""Nonlinear rotating-orbit navigation with an irreversible capture command."""

from functools import cache
from itertools import product
from math import hypot
from random import Random

import numpy as np
from scipy.linalg import expm, solve_discrete_are

from wide_transfer.typed_portfolio import NumericalTokens


HORIZON, DT, RADIUS, OMEGA = 61, .45, 12., .18
GRAVITY = OMEGA**2 * RADIUS**3
THRUST = tuple(product((-.20, 0., .20), repeat=2))
CAPTURE, REMAP = len(THRUST), 4
CAPTURE_POS, CAPTURE_SPEED = .19, .095
DROPOUT, DISTURBANCE = .04, .025
GOAL, NEW_GOAL = (0., 0.), (-.36, .32)


def rates(state, thrust):
    x, y, vx, vy = state
    orbit_x = RADIUS + x
    gravity = GRAVITY / hypot(orbit_x, y)**3
    radial = (OMEGA**2 - gravity) * orbit_x + 2 * OMEGA * vy + thrust[0]
    tangential = (OMEGA**2 - gravity) * y - 2 * OMEGA * vx + thrust[1]
    return vx, vy, radial, tangential


def advance(state, thrust):
    def displaced(velocity, duration):
        return tuple(value + step * duration for value, step in zip(state, velocity, strict=True))

    first = rates(state, thrust)
    second = rates(displaced(first, DT / 2), thrust)
    third = rates(displaced(second, DT / 2), thrust)
    fourth = rates(displaced(third, DT), thrust)
    return tuple(value + DT * (a + 2 * b + 2 * c + d) / 6
                 for value, a, b, c, d in zip(state, first, second, third, fourth, strict=True))


def target(law):
    return NEW_GOAL if law == "objective" else GOAL


def can_capture(state, law):
    x, y, vx, vy = state
    goal_x, goal_y = target(law)
    return hypot(x - goal_x, y - goal_y) <= CAPTURE_POS and hypot(vx, vy) <= CAPTURE_SPEED


class Rendezvous:
    actions = tuple(range(CAPTURE + 1))

    def __init__(self, rng, spec):
        self.rng, self.floor = rng, spec.baseline
        self.encoder = NumericalTokens(np.array((-3., -3., -1.5, -1.5)), np.array((3., 3., 1.5, 1.5)))

    def read(self, law):
        public = (*self.state[:2], 0., 0.) if law == "observation" else self.state
        return self.encoder.read(np.asarray(public), revision=law == "observation")

    def reset(self, regime, active):
        self.state = tuple(self.rng.uniform(-bound, bound) for bound in (.80, .80, .18, .18))
        self.noise = Random(self.rng.getrandbits(64))
        self.elapsed = 0
        self.encoder.reset()
        return self.read(regime if active else "stationary")

    def step(self, command, regime, active):
        law = regime if active else "stationary"
        raw = (command + REMAP) % len(self.actions) if law == "actions" else command
        self.elapsed += 1
        if raw == CAPTURE:
            captured = can_capture(self.state, law) and (law != "dynamics" or self.noise.random() >= DROPOUT)
            return self.read(law), 1. if captured else self.floor, True
        force = THRUST[raw]
        if law == "dynamics":
            force = tuple(value + self.noise.uniform(-DISTURBANCE, DISTURBANCE) for value in force)
        self.state = advance(self.state, force)
        done = self.elapsed >= HORIZON - 1 or hypot(*self.state[:2]) >= 3.
        return self.read(law), self.floor if done else 0., done

    def close(self):
        pass


@cache
def local_controller():
    kernel = np.zeros((6, 6))
    kernel[0, 2] = kernel[1, 3] = 1.
    kernel[2, 0] = 3 * OMEGA**2
    kernel[2, 3] = 2 * OMEGA
    kernel[3, 2] = -2 * OMEGA
    kernel[2, 4] = kernel[3, 5] = 1.
    exact = expm(DT * kernel)
    position_cost = np.diag((4., 4., 1., 1.))
    force_cost = np.eye(2) * .18
    horizon_cost = solve_discrete_are(exact[:4, :4], exact[:4, 4:], position_cost, force_cost)
    return horizon_cost, force_cost


class RendezvousWitness:
    def __init__(self, task, law):
        self.task, self.law = task, law
        self.reference = np.asarray((*target(law), 0., 0.))
        self.feedforward = np.asarray(rates(self.reference, (0., 0.))[2:])
        self.state_cost, self.input_cost = local_controller()

    def action(self):
        if can_capture(self.task.state, self.law):
            choice = CAPTURE
        else:
            def cost(thrust):
                offset = np.asarray(advance(self.task.state, thrust)) - self.reference
                effort = np.asarray(thrust) + self.feedforward
                return float(offset @ self.state_cost @ offset + effort @ self.input_cost @ effort)

            choice = min(range(len(THRUST)), key=lambda index: cost(THRUST[index]))
        return (choice - REMAP) % len(self.task.actions) if self.law == "actions" else choice
