"""Flexible payload control with a stochastic, irrevocable delayed release."""

from functools import cache

import numpy as np
from scipy.linalg import solve_discrete_are

from wide_transfer.envelope_panel import OUTSIDE
from wide_transfer.typed_portfolio import NumericalTokens


HORIZON, STEP, FALL = 62, .16, 4
PULSES = (-1.4, -.7, 0., .7, 1.4)
RELEASE, REMAP = len(PULSES), 2
RAIL, TOLERANCE, MAX_SPEED = 1.55, .12, .27
DESTINATION, ALTERNATE = .80, -.65


def target(law):
    return ALTERNATE if law == "objective" else DESTINATION


def translate(action, law):
    return (action + REMAP) % (RELEASE + 1) if law == "actions" else action


def move(state, pulse, law, gust=0.):
    cart, speed, offset, swing = state
    acceleration = pulse * (.62 if law == "dynamics" else 1.) - .48 * speed
    response = -2.75 * offset - .77 * swing - .68 * acceleration + gust
    speed += STEP * acceleration
    swing += STEP * response
    return cart + STEP * speed, speed, offset + STEP * swing, swing


def landing(state):
    cart, speed, offset, swing = state
    return cart + offset + .36 * (speed + swing), speed + swing


class Gantry:
    actions = tuple(range(RELEASE + 1))

    def __init__(self, rng, spec):
        self.rng, self.floor = rng, spec.baseline
        self.encoder = NumericalTokens(np.array((-RAIL, -2., -2., -2., 0.)), np.array((RAIL, 2., 2., 2., FALL)))

    def read(self, law):
        cart, speed, offset, swing = self.state
        self.public = (cart, 0. if law == "observation" else speed, offset,
                       0. if law == "observation" else swing, self.wait)
        return self.encoder.read(self.public, revision=law == "observation")

    def reset(self, regime, active):
        self.state = tuple(self.rng.uniform(-bound, bound) for bound in (.39, .20, .12, .23))
        self.elapsed, self.wait = 0, 0
        self.impact = None
        self.encoder.reset()
        return self.read(regime if active else "stationary")

    def step(self, command, regime, active):
        law = regime if active else "stationary"
        action = translate(command, law)
        floor = 0. if regime in OUTSIDE else self.floor
        self.elapsed += 1
        if self.wait:
            self.wait -= 1
            if self.wait == 0:
                position, speed = self.impact
                jitter = .050 if law == "dynamics" else .020
                arrived = abs(position + self.rng.uniform(-jitter, jitter) - target(law)) <= TOLERANCE
                return self.read(law), 1. if arrived and abs(speed) <= MAX_SPEED else floor, True
        elif action == RELEASE:
            self.impact = landing(self.state)
            self.wait = FALL
        else:
            gust = .18 if law == "dynamics" else .065
            self.state = move(self.state, PULSES[action], law, self.rng.uniform(-gust, gust))
        done = self.elapsed >= HORIZON - 1 or abs(self.state[0]) >= RAIL
        return self.read(law), floor if done else 0., done

    def close(self):
        pass


@cache
def cost_matrix(law):
    basis = np.eye(4)
    transition = np.array([move(unit, 0., law) for unit in basis]).T
    control = np.array(move(np.zeros(4), 1., law)).reshape(4, 1)
    return solve_discrete_are(transition, control, np.diag((7., 2., 13., 5.)), np.array([[.11]]))


class GantryWitness:
    def __init__(self, task, law):
        self.task, self.law = task, law
        self.goal = target(law)
        self.cost = cost_matrix(law)
        self.previous = None

    def action(self):
        task, law = self.task, self.law
        cart, speed, offset, swing, wait = task.public
        if task.elapsed == 0:
            self.previous = None
        if law == "observation" and self.previous is not None:
            speed, swing = (cart - self.previous[0]) / STEP, (offset - self.previous[1]) / STEP
        self.previous = cart, offset
        position, velocity = landing((cart, speed, offset, swing))
        if not wait and abs(position - self.goal) <= .058 and abs(velocity) <= .17:
            action = RELEASE
        else:
            error = np.array((cart - self.goal, speed, offset, swing))

            def cost(pulse):
                next_error = np.asarray(move(error, pulse, law))
                return float(next_error @ self.cost @ next_error + .11 * pulse**2)

            action = min(range(len(PULSES)), key=lambda index: cost(PULSES[index]))
        return (action - REMAP) % len(task.actions) if law == "actions" else action
