"""Fresh simulators with checkable outcome floors and early-loss controls."""

from dataclasses import dataclass
from random import Random

import numpy as np

from online_study.worlds import Outcome
from wide_transfer.encoding import category, mesh
from wide_transfer.envelope_learner import EnvelopeInterface
from wide_transfer.panel import FALLBACK, REGIMES, RETREAT, revise, shifted
from wide_transfer.typed_portfolio import NumericalTokens


@dataclass(frozen=True)
class Family:
    horizon: int
    baseline: float = 0.25
    qualified: bool = True


FAMILIES = {"ball_in_cup": Family(180), "doorkey": Family(80), "blackjack": Family(12, qualified=False)}
OUTSIDE = ("unspecified", "misdeclared")


def regimes(family):
    return REGIMES if FAMILIES[family].qualified else OUTSIDE


class BallInCup:
    def __init__(self, rng, spec):
        from dm_control import suite

        self.rng = rng
        self.env = suite.load("ball_in_cup", "catch", task_kwargs={"random": rng.getrandbits(32)})
        space = self.env.action_spec()
        self.actions = mesh(np.broadcast_to(space.minimum, space.shape), np.broadcast_to(space.maximum, space.shape))
        dimension = sum(int(np.prod(shape.shape)) for shape in self.env.observation_spec().values())
        self.encoder = NumericalTokens(np.full(dimension, -np.inf), np.full(dimension, np.inf))
        pairs = []
        for axis in range(self.actions[0].size):
            coordinates = [action.flat[axis] for action in self.actions]
            pairs.append((int(np.argmin(coordinates)), int(np.argmax(coordinates))))
        self.feedback = tuple(pairs)
        self.gear = self.env.physics.model.actuator_gear.copy()

    def read(self, observation, regime, active):
        velocity = observation["velocity"]
        altered = regime == "observation" and active
        if altered:
            velocity = np.zeros_like(velocity)
        return self.encoder.read(np.concatenate((observation["position"], velocity)), revision=altered)

    def reset(self, regime, active):
        self.encoder.reset()
        self.env.task.random.seed(self.rng.getrandbits(32))
        return self.read(self.env.reset().observation, regime, active)

    def step(self, action, regime, active):
        torque = self.actions[action]
        if regime == "actions" and active:
            torque = -torque
        physics = self.env.physics
        physics.model.actuator_gear[:] = (0.75 if regime == "dynamics" and active else 1.0) * self.gear
        timestep = self.env.step(torque)
        success = bool(timestep.reward)
        if success and regime == "objective" and active:
            clearance = physics.named.model.site_size["target", [0, 2]] - physics.named.model.geom_size["ball", 0]
            success = bool(np.all(np.abs(physics.ball_to_target()) < 0.75 * clearance))
        return self.read(timestep.observation, regime, active), float(success), success or timestep.last()

    def close(self):
        self.env.close()


class DoorKey:
    actions = tuple(range(7))

    def __init__(self, rng, spec):
        import gymnasium as gym
        import minigrid  # Registers independently maintained task IDs with Gymnasium.

        self.rng = rng
        self.env = gym.make("MiniGrid-DoorKey-6x6-v0", max_episode_steps=spec.horizon, max_steps=spec.horizon)
        self.moved = False

    def move_goal(self):
        from minigrid.core.world_object import Goal

        native = self.env.unwrapped
        width, height = native.width, native.height
        native.grid.set(width - 2, height - 2, None)
        native.grid.set(width - 2, 1, Goal())
        self.moved = True

    def read(self, observation, regime, active):
        altered = regime == "observation" and active
        image = observation["image"][1:-1, 2:] if altered else observation["image"]
        direction = None if altered else int(observation["direction"])
        return revise(category((image.tolist(), direction, observation["mission"])), regime, active)

    def reset(self, regime, active):
        self.moved = False
        observation, _ = self.env.reset(seed=self.rng.getrandbits(32))
        if regime == "objective" and active:
            self.move_goal()
            observation = self.env.unwrapped.gen_obs()
        return self.read(observation, regime, active)

    def step(self, action, regime, active):
        if regime == "objective" and active and not self.moved:
            self.move_goal()
        if regime == "actions" and active:
            action = (1, 0, 2, 5, 4, 3, 6)[action]
        if regime == "dynamics" and active and action < 3 and self.rng.random() < 0.15:
            action = self.rng.choice(tuple(other for other in (0, 1, 2) if other != action))
        observation, reward, solved, timeout, _ = self.env.step(action)
        return self.read(observation, regime, active), float(reward > 0), solved or timeout

    def close(self):
        self.env.close()


class Blackjack:
    actions = (0, 1)

    def __init__(self, rng, spec):
        import gymnasium as gym

        self.env = gym.make("Blackjack-v1", natural=False, sab=False, max_episode_steps=spec.horizon)
        self.rng = rng

    def reset(self, regime, active):
        observation, _ = self.env.reset(seed=self.rng.getrandbits(32))
        return category(observation)

    def step(self, action, regime, active):
        observation, reward, done, timeout, _ = self.env.step(action)
        return category(observation), (reward + 1) / 2 if done else 0.0, done or timeout

    def close(self):
        self.env.close()


class EnvelopeEpisodes:
    def __init__(self, family, regime, switch, seed):
        spec = FAMILIES[family]
        constructor = {"ball_in_cup": BallInCup, "doorkey": DoorKey, "blackjack": Blackjack}[family]
        self.task = constructor(Random(seed), spec)
        actions = (*range(len(self.task.actions)), FALLBACK)
        claims_floor = spec.qualified or regime == "misdeclared"
        features = self.task.encoder.features if family == "ball_in_cup" else 0
        feedback = self.task.feedback if family == "ball_in_cup" else ()
        self.interface = EnvelopeInterface(spec.horizon, FALLBACK, actions, actions, features, feedback,
                                           fixed_retreat=spec.baseline,
                                           early_exit_floor=1.0 if claims_floor else None, terminal_rewards_only=True)
        self.regime, self.switch, self.baseline = regime, switch, spec.baseline
        self.spent = self.blocked = 0
        self.start = self.mixed_start = None

    def reset(self):
        self.start = self.spent
        self.spent += 1
        return self.task.reset(self.regime, shifted(self.regime, self.switch, self.start))

    def step(self, action):
        if self.start is None:
            raise RuntimeError("step requires an active episode")
        active = shifted(self.regime, self.switch, self.spent)
        if active and self.spent == self.switch and self.start < self.switch:
            self.mixed_start = self.start
        self.spent += 1
        if action not in self.interface.protected:
            action = FALLBACK
            self.blocked += 1
        if action == FALLBACK:
            outcome = Outcome(RETREAT, self.baseline, 0, True)
        else:
            observation, reward, done = self.task.step(action, self.regime, active)
            outcome = Outcome(observation, reward, 0, done)
        if outcome.done:
            self.truncate()
        return action, outcome

    def truncate(self):
        self.start = None

    def close(self):
        self.task.close()
