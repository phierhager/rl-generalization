"""Three-axis pointing with coupled inertial dynamics and wheel momentum limits."""

from math import atan2, cos, sin

import numpy as np

from wide_transfer.evidence_frontier_tasks import PublicTask, translate


HORIZON = 81
TORQUES = np.vstack((np.zeros(3), .85 * np.eye(3), -.85 * np.eye(3), .23 * np.eye(3), -.23 * np.eye(3)))
MOMENTUM_LIMIT = 1.48


def rotate(vector):
    angle = np.linalg.norm(vector)
    return np.r_[1., np.zeros(3)] if angle <= 1e-12 else np.r_[cos(angle / 2), sin(angle / 2) * vector / angle]


def multiply(one, other):
    left, right = one[1:], other[1:]
    return np.r_[one[0] * other[0] - left @ right,
                 one[0] * right + other[0] * left + np.cross(left, right)]


def difference(before, after):
    relative = multiply(before * (1, -1, -1, -1), after)
    if relative[0] < 0:
        relative = -relative
    size = np.linalg.norm(relative[1:])
    return np.zeros(3) if size <= 1e-12 else 2 * atan2(size, relative[0]) * relative[1:] / size


def random_turn(rng, angles):
    direction = np.asarray([rng.gauss(0., 1.) for _ in range(3)])
    return rotate(direction / max(np.linalg.norm(direction), 1e-12) * rng.uniform(*angles))


class Gyroscope(PublicTask):
    actions = tuple(range(len(TORQUES)))

    def __init__(self, rng, spec):
        low = (-1.,) * 8 + (-4.,) * 3 + (-MOMENTUM_LIMIT,) * 3 + (0., 0., 0.)
        high = (1.,) * 8 + (4.,) * 3 + (MOMENTUM_LIMIT,) * 3 + (.13, spec.horizon, 11.)
        super().__init__(rng, spec, low, high)

    def target(self, law):
        return multiply(self.goal, rotate(np.array((.25, -.40, .95)))) if law == "objective" else self.goal

    def view(self, law):
        speed = np.zeros(3) if law == "observation" else self.speed
        return *self.orientation, *self.target(law), *speed, *self.momentum, self.dt, self.elapsed, self.dwell

    def reset(self, regime, active):
        self.encoder.reset()
        self.orientation, self.goal = random_turn(self.rng, (.1, 1.15)), random_turn(self.rng, (.35, 1.65))
        self.base_inertia = np.array((.55, .80, 1.08)) * np.array([self.rng.uniform(.90, 1.10) for _ in range(3)])
        self.speed = np.array([self.rng.uniform(-.08, .08) for _ in range(3)])
        self.momentum = np.zeros(3)
        self.elapsed, self.dwell, self.dt = 0, 0, .1
        return self.read(regime if active else "stationary")

    def step(self, command, regime, active):
        law = regime if active else "stationary"
        chosen = translate(command, law, len(TORQUES), 4)
        inertia = self.base_inertia * ((1.25, .83, 1.18) if law == "dynamics" else 1.)
        torque = TORQUES[chosen] * (.82 if law == "dynamics" else 1.)
        self.dt = self.rng.uniform(.083, .117)
        disturbance = np.array([self.rng.gauss(0., .025) for _ in range(3)])
        coupling = np.cross(self.speed, inertia * self.speed + self.momentum)
        self.speed += self.dt * (torque + disturbance - coupling - .27 * self.speed) / inertia
        self.momentum = self.momentum * (1. - .20 * self.dt) - self.dt * torque
        self.orientation = multiply(self.orientation, rotate(self.speed * self.dt))
        self.orientation /= np.linalg.norm(self.orientation)
        self.elapsed += 1
        error = np.linalg.norm(difference(self.orientation, self.target(law)))
        close = error < (.13 if law == "objective" else .17) and np.linalg.norm(self.speed) < .20
        self.dwell = self.dwell + 1 if close else 0
        complete = self.dwell >= (11 if law == "objective" else 8)
        stopped = np.max(np.abs(self.momentum)) >= MOMENTUM_LIMIT or np.linalg.norm(self.speed) >= 3.5
        done = complete or stopped or self.elapsed >= self.horizon - 1
        payout = 1. if complete and not stopped else self.floor if done else 0.
        return self.read(law), payout, done


class GyroscopeWitness:
    def __init__(self, task, law):
        self.task, self.law, self.previous = task, law, None

    def action(self):
        values = np.asarray(self.task.public)
        orientation, target, speed = values[:4], values[4:8], values[8:11]
        momentum, step = values[11:14], values[14]
        if self.law == "observation" and self.previous is not None:
            speed = difference(self.previous, orientation) / step
        self.previous = orientation
        inertia = np.array((.55, .80, 1.08)) * ((1.25, .83, 1.18) if self.law == "dynamics" else 1.)
        error = difference(orientation, target)
        desired = inertia * (2.8 * error - 2.05 * speed) + np.cross(speed, inertia * speed + momentum) + .27 * speed
        available = TORQUES * (.82 if self.law == "dynamics" else 1.)
        limits = np.max(np.abs(momentum - .12 * available), axis=1) > MOMENTUM_LIMIT - .02
        distance = np.square(available - desired).sum(axis=1)
        chosen = int(np.argmin(distance + 10. * limits))
        return translate(chosen, self.law, len(TORQUES), -4)
