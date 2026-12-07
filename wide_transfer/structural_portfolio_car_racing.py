"""Bounded progress and stopping objectives on native continuous Box2D tracks."""

from math import atan2, cos, hypot, sin
from random import Random

import numpy as np

from wide_transfer.typed_portfolio import NumericalTokens


HORIZON, PROGRESS_GOAL, STOP_GOAL = 101, 12, 8
STEERING = (-1., -.5, 0., .5, 1.)
EFFORTS = ((0., 0.), (.4, 0.), (.85, 0.), (0., .7))
CONTROLS = tuple((steering, *effort) for steering in STEERING for effort in EFFORTS)
LOOKAHEAD = (0, 1, 3, 6, 10)


class CarRacing:
    actions = tuple(range(len(CONTROLS)))

    def __init__(self, rng, spec):
        from gymnasium.envs.box2d.car_racing import CarRacing as NativeCarRacing

        self.rng, self.floor = rng, spec.baseline
        self.env = NativeCarRacing(continuous=True, render_mode=None)
        self.env._render = self.no_pixels
        width = 3 + 2 * len(LOOKAHEAD)
        self.encoder = NumericalTokens(np.full(width, -np.inf), np.full(width, np.inf))

    @staticmethod
    def no_pixels(mode):
        if mode != "state_pixels":
            raise ValueError("the numerical adapter only omits the unused pixel frame")
        return np.empty((0, 0, 3), dtype=np.uint8)

    def local_frame(self):
        hull = self.env.car.hull
        x, y = hull.position
        angle = float(hull.angle)
        distance = np.square(self.track[:, 0] - x) + np.square(self.track[:, 1] - y)
        index = int(distance.argmin())
        ahead = self.track[(index + np.asarray(LOOKAHEAD)) % len(self.track)] - (x, y)
        rotation = np.asarray(((cos(angle), -sin(angle)), (sin(angle), cos(angle))))
        return ahead @ rotation, hull

    def read(self, mode):
        points, hull = self.local_frame()
        longitudinal = -sin(hull.angle) * hull.linearVelocity[0] + cos(hull.angle) * hull.linearVelocity[1]
        lateral = cos(hull.angle) * hull.linearVelocity[0] + sin(hull.angle) * hull.linearVelocity[1]
        velocity = (lateral / 7., longitudinal / 22., hull.angularVelocity)
        if mode == "observation":
            points[-2:] = 0.
        return self.encoder.read(np.r_[velocity, points.ravel() / 10.], revision=mode == "observation")

    def reset(self, regime, active):
        self.env.reset(seed=self.rng.getrandbits(32))
        self.track = np.asarray([point[2:4] for point in self.env.track])
        self.noise = Random(self.rng.getrandbits(64))
        self.steps = 0
        self.encoder.reset()
        return self.read(regime if active else "stationary")

    def step(self, command, regime, active):
        mode = regime if active else "stationary"
        steering, throttle, brake = CONTROLS[command]
        if mode == "actions":
            steering = -steering
        if mode == "dynamics" and self.noise.random() < .12:
            steering = throttle = brake = 0.
        _, _, ended, truncated, _ = self.env.step(np.asarray((steering, throttle, brake)))
        self.steps += 1
        tiles = self.env.tile_visited_count
        speed = hypot(*self.env.car.hull.linearVelocity)
        won = tiles >= STOP_GOAL and speed <= 10. if mode == "objective" else tiles >= PROGRESS_GOAL
        done = bool(won or ended or truncated or self.steps >= HORIZON - 1)
        return self.read(mode), (1. if won else self.floor) if done else 0., done

    def close(self):
        self.env.close()


class RacingWitness:
    def __init__(self, task, regime):
        self.task, self.regime = task, regime

    def action(self):
        points, hull = self.task.local_frame()
        target = points[2] if self.regime == "observation" else points[3]
        speed = hypot(*hull.linearVelocity)
        demand = 1.7 * atan2(*target) - .1 * float(hull.angularVelocity)
        steering = min(range(len(STEERING)), key=lambda index: abs(demand - STEERING[index]))
        if self.regime == "actions":
            steering = len(STEERING) - 1 - steering
        stopping = self.regime == "objective" and self.task.env.tile_visited_count >= STOP_GOAL
        if stopping or speed > 29.:
            effort = 3
        elif speed > 24.:
            effort = 1
        else:
            effort = 2
        return steering * len(EFFORTS) + effort
