"""New native task families for the frozen action-response learner."""

from functools import cache
from random import Random

import numpy as np

from wide_transfer.encoding import category, mesh
from wide_transfer.envelope_learner import EnvelopeInterface
from wide_transfer.envelope_panel import OUTSIDE, EnvelopeEpisodes, Family
from wide_transfer.panel import FALLBACK, REGIMES, revise
from wide_transfer.typed_portfolio import NumericalTokens


FAMILIES = {"finger": Family(180), "taxi": Family(120), "cliff": Family(60, qualified=False)}


def regimes(family):
    return REGIMES if FAMILIES[family].qualified else OUTSIDE


class Finger:
    def __init__(self, rng, spec):
        from dm_control import suite

        self.rng = rng
        self.env = suite.load("finger", "turn_easy", task_kwargs={"random": rng.getrandbits(32)})
        action_spec = self.env.action_spec()
        self.actions = mesh(np.broadcast_to(action_spec.minimum, action_spec.shape),
                            np.broadcast_to(action_spec.maximum, action_spec.shape))
        dimension = sum(int(np.prod(field.shape)) for field in self.env.observation_spec().values())
        self.encoder = NumericalTokens(np.full(dimension, -np.inf), np.full(dimension, np.inf))
        self.feedback = tuple((min(range(len(self.actions)), key=lambda a: self.actions[a][axis]),
                               max(range(len(self.actions)), key=lambda a: self.actions[a][axis]))
                              for axis in range(self.actions[0].size))
        self.damping = float(self.env.physics.named.model.dof_damping["hinge"])
        self.moved = False

    def move_target(self):
        physics = self.env.physics
        axes = ["x", "z"]
        hinge = physics.named.data.xanchor["hinge", axes]
        source = physics.named.model.site_pos["target", axes].copy()
        physics.named.model.site_pos["target", axes] = 2 * hinge - source
        physics.forward()
        self.moved = True

    def read(self, observation, regime, active):
        altered = regime == "observation" and active
        values = [np.zeros_like(value) if altered and name in ("velocity", "touch") else value
                  for name, value in observation.items()]
        return self.encoder.read(np.concatenate([np.asarray(value).ravel() for value in values]), revision=altered)

    def reset(self, regime, active):
        self.moved = False
        self.encoder.reset()
        self.env.task.random.seed(self.rng.getrandbits(32))
        observation = self.env.reset().observation
        if regime == "objective" and active:
            self.move_target()
            observation = self.env.task.get_observation(self.env.physics)
        return self.read(observation, regime, active)

    def step(self, action, regime, active):
        if regime == "objective" and active and not self.moved:
            self.move_target()
        physics = self.env.physics
        physics.named.model.dof_damping["hinge"] = self.damping * (1.65 if regime == "dynamics" and active else 1.0)
        control = self.actions[action]
        if regime == "actions" and active:
            control = control[::-1].copy()
        timestep = self.env.step(control)
        success = bool(timestep.reward)
        return self.read(timestep.observation, regime, active), float(success), success or timestep.last()

    def close(self):
        self.env.close()


@cache
def rainy_transitions():
    from gymnasium.envs.toy_text.taxi import TaxiEnv

    world = TaxiEnv(is_rainy=True)
    try:
        return world.P
    finally:
        world.close()


class Taxi:
    actions = tuple(range(6))

    def __init__(self, rng, spec):
        import gymnasium as gym

        self.rng = rng
        self.env = gym.make("Taxi-v3", max_episode_steps=spec.horizon)
        self.dry = self.env.unwrapped.P
        self.moved = False

    def redirect(self):
        native = self.env.unwrapped
        row, column, passenger, goal = native.decode(native.s)
        goal = (goal + 1) % 4
        if goal == passenger:
            goal = (goal + 1) % 4
        native.s = native.encode(row, column, passenger, goal)
        self.moved = True
        return native.s

    def read(self, state, regime, active):
        if regime == "observation" and active:
            row, column, _, goal = self.env.unwrapped.decode(state)
            return revise(category((row, column, goal)), regime, True)
        return int(state)

    def reset(self, regime, active):
        self.moved = False
        observation, _ = self.env.reset(seed=self.rng.getrandbits(32))
        if regime == "objective" and active:
            observation = self.redirect()
        return self.read(observation, regime, active)

    def step(self, action, regime, active):
        if regime == "objective" and active and not self.moved:
            self.redirect()
        self.env.unwrapped.P = rainy_transitions() if regime == "dynamics" and active else self.dry
        if regime == "actions" and active:
            action = (1, 0, 3, 2, 5, 4)[action]
        observation, reward, solved, timeout, _ = self.env.step(action)
        return self.read(observation, regime, active), float(solved and reward > 0), solved or timeout

    def close(self):
        self.env.close()


class Cliff:
    actions = tuple(range(4))

    def __init__(self, rng, spec):
        import gymnasium as gym

        self.rng = rng
        self.env = gym.make("CliffWalking-v1", max_episode_steps=spec.horizon, is_slippery=True)

    def reset(self, regime, active):
        observation, _ = self.env.reset(seed=self.rng.getrandbits(32))
        return int(observation)

    def step(self, action, regime, active):
        observation, reward, solved, timeout, _ = self.env.step(action)
        return int(observation), float(solved), solved or timeout or reward == -100

    def close(self):
        self.env.close()


class TransportEpisodes(EnvelopeEpisodes):
    def __init__(self, family, regime, switch, seed):
        spec = FAMILIES[family]
        task = {"finger": Finger, "taxi": Taxi, "cliff": Cliff}[family]
        self.task = task(Random(seed), spec)
        actions = (*range(len(self.task.actions)), FALLBACK)
        features = self.task.encoder.features if family == "finger" else 0
        pairs = self.task.feedback if family == "finger" else ()
        self.interface = EnvelopeInterface(spec.horizon, FALLBACK, actions, actions, features, pairs,
                                           fixed_retreat=spec.baseline,
                                           early_exit_floor=1.0 if spec.qualified or regime == "misdeclared" else None,
                                           terminal_rewards_only=True)
        self.regime, self.switch, self.baseline = regime, switch, spec.baseline
        self.spent = self.blocked = 0
        self.start = self.mixed_start = None
