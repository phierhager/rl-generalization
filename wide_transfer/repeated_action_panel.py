"""Native puzzle, manipulation, and irreversible-outcome tasks selected after sealing."""

from functools import cache
from random import Random

import numpy as np

from wide_transfer.encoding import category, mesh
from wide_transfer.envelope_learner import EnvelopeInterface
from wide_transfer.envelope_panel import OUTSIDE, EnvelopeEpisodes, Family
from wide_transfer.panel import FALLBACK, REGIMES
from wide_transfer.spatial_goal import SpatialToken
from wide_transfer.typed_portfolio import NumericalTokens


FAMILIES = {"cube": Family(96), "fetch_slide": Family(160), "asterix": Family(80, qualified=False)}


def regimes(family):
    return REGIMES if FAMILIES[family].qualified else OUTSIDE


@cache
def cube_kernel(horizon):
    import jax
    from jumanji.environments.logic.rubiks_cube.env import RubiksCube
    from jumanji.environments.logic.rubiks_cube.generator import ScramblingGenerator
    from jumanji.environments.logic.rubiks_cube.utils import make_solved_cube, rotate_cube

    env = RubiksCube(generator=ScramblingGenerator(cube_size=2, num_scrambles_on_reset=4), time_limit=horizon)
    shape = tuple(map(int, np.asarray(env.action_spec.num_values)))
    commands = tuple(np.asarray(command, dtype=np.int32) for command in np.ndindex(*shape))
    return (jax.jit(env.reset), jax.jit(env.step), jax.random.PRNGKey, commands,
            np.asarray(rotate_cube(make_solved_cube(2), 0)))


class Cube:
    def __init__(self, rng, spec):
        self.rng = rng
        self.horizon = spec.horizon
        self.restart, self.interact, self.key, self.commands, self.alternate = cube_kernel(spec.horizon)
        self.actions = tuple(range(len(self.commands)))
        self.cache = {}

    def read(self, cube, regime, active):
        observed = np.asarray(cube).reshape(6, -1)
        masked = regime == "observation" and active
        if masked:
            observed = observed.copy()
            observed[0] = 6
            observed[3] = 6
        key = masked, observed.tobytes().hex()
        if key not in self.cache:
            self.cache[key] = SpatialToken(category(key), observed)
        return self.cache[key]

    def reset(self, regime, active):
        self.state, timestep = self.restart(self.key(np.uint32(self.rng.getrandbits(32))))
        return self.read(timestep.observation.cube, regime, active)

    def step(self, action, regime, active):
        if regime == "dynamics" and active and self.rng.random() < 0.15:
            action = self.rng.choice(tuple(other for other in self.actions if other != action))
        command = self.commands[action]
        if regime == "actions" and active:
            command = command.copy()
            command[-1] = (1, 0, 2)[command[-1]]
        self.state, timestep = self.interact(self.state, command)
        cube = timestep.observation.cube
        success = np.array_equal(cube, self.alternate) if regime == "objective" and active else bool(timestep.reward)
        timeout = int(timestep.observation.step_count) >= self.horizon
        return self.read(cube, regime, active), float(success), success or timeout

    def close(self):
        pass


class FetchSlide:
    def __init__(self, rng, spec):
        import gymnasium as gym
        import gymnasium_robotics

        gym.register_envs(gymnasium_robotics)
        self.rng = rng
        self.env = gym.make("FetchSlide-v4", max_episode_steps=spec.horizon)
        space = self.env.action_space
        self.commands = tuple(command.astype(space.dtype) for command in mesh(space.low, space.high)
                              if command[-1] == 0 and np.abs(command).max() in (0, 0.5, 1))
        self.actions = tuple(range(len(self.commands)))
        size = self.env.observation_space["observation"].shape[0] + self.env.observation_space["achieved_goal"].shape[0]
        self.encoder = NumericalTokens(np.full(size, -np.inf), np.full(size, np.inf))
        self.feedback = tuple((min(self.actions, key=lambda a: self.commands[a][axis]),
                               max(self.actions, key=lambda a: self.commands[a][axis])) for axis in range(3))
        self.contacts = [self.env.unwrapped.model.geom(name) for name in ("table0", "object0")]
        self.friction = [geom.friction.copy() for geom in self.contacts]

    def redirect(self):
        native = self.env.unwrapped
        native.goal = native.goal.copy()
        native.goal[1] = 2 * native.initial_gripper_xpos[1] - native.goal[1]
        self.redirected = True

    def read(self, observation, regime, active):
        masked = regime == "observation" and active
        relative = observation["desired_goal"] - observation["achieved_goal"]
        if masked:
            relative = np.zeros_like(relative)
        return self.encoder.read(np.concatenate((observation["observation"], relative)), revision=masked)

    def reset(self, regime, active):
        self.encoder.reset()
        observation, _ = self.env.reset(seed=self.rng.getrandbits(32))
        self.redirected = False
        if regime == "objective" and active:
            self.redirect()
            observation = dict(observation, desired_goal=self.env.unwrapped.goal.copy())
        return self.read(observation, regime, active)

    def step(self, action, regime, active):
        if regime == "objective" and active and not self.redirected:
            self.redirect()
        factor = 1.8 if regime == "dynamics" and active else 1.0
        for geom, friction in zip(self.contacts, self.friction, strict=True):
            geom.friction[:] = factor * friction
        command = self.commands[action]
        if regime == "actions" and active:
            command = command.copy()
            command[:2] *= -1
        observation, _, ended, timeout, info = self.env.step(command)
        success = bool(info["is_success"])
        return self.read(observation, regime, active), float(success), success or ended or timeout

    def close(self):
        self.env.close()


class Asterix:
    def __init__(self, rng, spec):
        from minatar import Environment

        self.rng = rng
        self.env = Environment("asterix")
        self.actions = tuple(self.env.minimal_action_set())

    def read(self):
        return category(np.packbits(self.env.state()).tobytes().hex())

    def reset(self, regime, active):
        self.env.seed(self.rng.getrandbits(32))
        self.env.last_action = self.actions[0]
        self.env.reset()
        return self.read()

    def step(self, action, regime, active):
        reward, ended = self.env.act(action)
        success = reward > 0 and not ended
        return self.read(), float(success), bool(success or ended)

    def close(self):
        pass


class RepeatedActionEpisodes(EnvelopeEpisodes):
    def __init__(self, family, regime, switch, seed):
        spec = FAMILIES[family]
        constructor = {"cube": Cube, "fetch_slide": FetchSlide, "asterix": Asterix}[family]
        self.task = constructor(Random(seed), spec)
        actions = (*self.task.actions, FALLBACK)
        features = self.task.encoder.features if family == "fetch_slide" else 0
        feedback = self.task.feedback if family == "fetch_slide" else ()
        self.interface = EnvelopeInterface(spec.horizon, FALLBACK, actions, actions, features, feedback,
                                           fixed_retreat=spec.baseline,
                                           early_exit_floor=1.0 if spec.qualified or regime == "misdeclared" else None,
                                           terminal_rewards_only=True)
        self.regime, self.switch, self.baseline = regime, switch, spec.baseline
        self.spent = self.blocked = 0
        self.start = self.mixed_start = None
