"""Native held-out tasks selected after the categorical learner was sealed."""

from functools import cache
from random import Random

import numpy as np

from wide_transfer.encoding import category, mesh
from wide_transfer.envelope_learner import EnvelopeInterface
from wide_transfer.envelope_panel import OUTSIDE, EnvelopeEpisodes, Family
from wide_transfer.panel import FALLBACK, REGIMES
from wide_transfer.spatial_goal import SpatialToken
from wide_transfer.typed_portfolio import NumericalTokens


FAMILIES = {"sliding_tiles": Family(96), "mountain_car": Family(180), "minesweeper": Family(40, qualified=False)}


def regimes(family):
    return REGIMES if FAMILIES[family].qualified else OUTSIDE


@cache
def tile_kernel(horizon):
    import jax
    import jax.numpy as jnp
    from jumanji.environments.logic.sliding_tile_puzzle.env import SlidingTilePuzzle
    from jumanji.environments.logic.sliding_tile_puzzle.generator import RandomWalkGenerator
    from jumanji.environments.logic.sliding_tile_puzzle.reward import SparseRewardFn

    native = SlidingTilePuzzle(generator=RandomWalkGenerator(grid_size=3, num_random_moves=8),
                               reward_fn=SparseRewardFn(), time_limit=horizon)
    altered, empty = native._move_empty_tile(native.solved_puzzle, jnp.asarray((2, 2)), jnp.int32(3))
    altered, _ = native._move_empty_tile(altered, empty, jnp.int32(0))
    return jax.jit(native.reset), jax.jit(native.step), jax.random.PRNGKey, np.asarray(altered)


class SlidingTiles:
    actions = tuple(range(4))

    def __init__(self, rng, spec):
        self.restart, self.interact, self.key, self.alternate = tile_kernel(spec.horizon)
        self.rng, self.horizon = rng, spec.horizon
        self.readouts = {}

    def read(self, puzzle, regime, active):
        board = np.asarray(puzzle)
        if regime == "observation" and active:
            board = board.copy()
            board[1, 1] = -1
        key = board.tobytes()
        if key not in self.readouts:
            self.readouts[key] = SpatialToken(category(key.hex()), board)
        return self.readouts[key]

    def reset(self, regime, active):
        self.state, timestep = self.restart(self.key(np.uint32(self.rng.getrandbits(32))))
        return self.read(timestep.observation.puzzle, regime, active)

    def step(self, action, regime, active):
        if regime == "dynamics" and active and self.rng.random() < 0.08:
            action = self.rng.randrange(len(self.actions))
        if regime == "actions" and active:
            action = (action + 2) % len(self.actions)
        self.state, timestep = self.interact(self.state, np.int32(action))
        board = timestep.observation.puzzle
        success = (bool(np.array_equal(board, self.alternate)) if regime == "objective" and active
                   else bool(timestep.reward))
        timeout = int(timestep.observation.step_count) >= self.horizon
        return self.read(board, regime, active), float(success), success or timeout

    def close(self):
        pass


class MountainCar:
    def __init__(self, rng, spec):
        import gymnasium as gym

        self.rng = rng
        self.env = gym.make("MountainCarContinuous-v0", max_episode_steps=spec.horizon)
        space = self.env.action_space
        self.commands = tuple(action.astype(space.dtype) for action in mesh(space.low, space.high))
        self.actions = tuple(range(len(self.commands)))
        force = [action[0] for action in self.commands]
        self.feedback = ((int(np.argmin(force)), int(np.argmax(force))),)
        self.power = self.env.unwrapped.power
        self.encoder = NumericalTokens(self.env.observation_space.low, self.env.observation_space.high)

    def read(self, observation, regime, active):
        masked = regime == "observation" and active
        if masked:
            observation = np.asarray((observation[0], 0), dtype=observation.dtype)
        return self.encoder.read(observation, revision=masked)

    def reset(self, regime, active):
        self.encoder.reset()
        observation, _ = self.env.reset(seed=self.rng.getrandbits(32))
        return self.read(observation, regime, active)

    def step(self, action, regime, active):
        command = self.commands[action]
        shifted_power = regime == "dynamics" and active
        self.env.unwrapped.power = 0.8 * self.power if shifted_power else self.power
        if shifted_power and self.rng.random() < 0.05:
            command = np.zeros_like(command)
        if regime == "actions" and active:
            command = -command
        observation, _, reached, timeout, _ = self.env.step(command)
        success = bool(observation[0] <= -1.10 and observation[1] < 0) if regime == "objective" and active else bool(reached)
        return self.read(observation, regime, active), float(success), success or timeout

    def close(self):
        self.env.close()


@cache
def mine_kernel():
    import jax
    from jumanji.environments.logic.minesweeper.env import Minesweeper
    from jumanji.environments.logic.minesweeper.generator import UniformSamplingGenerator

    native = Minesweeper(generator=UniformSamplingGenerator(num_rows=5, num_cols=5, num_mines=5))
    commands = tuple(np.asarray(cell, dtype=np.int32) for cell in np.ndindex(5, 5))
    return jax.jit(native.reset), jax.jit(native.step), jax.random.PRNGKey, commands


class HiddenMines:
    def __init__(self, rng, spec):
        self.rng = rng
        self.restart, self.interact, self.key, self.commands = mine_kernel()
        self.actions = tuple(range(len(self.commands)))

    def read(self, observation):
        board = np.asarray(observation.board)
        return SpatialToken(category(board), board)

    def reset(self, regime, active):
        self.state, timestep = self.restart(self.key(np.uint32(self.rng.getrandbits(32))))
        return self.read(timestep.observation)

    def step(self, action, regime, active):
        self.state, timestep = self.interact(self.state, self.commands[action])
        ended = bool(timestep.last())
        return self.read(timestep.observation), float(ended and timestep.reward > 0), ended

    def close(self):
        pass


class SpatialEpisodes(EnvelopeEpisodes):
    def __init__(self, family, regime, switch, seed):
        spec = FAMILIES[family]
        factory = {"sliding_tiles": SlidingTiles, "mountain_car": MountainCar, "minesweeper": HiddenMines}
        self.task = factory[family](Random(seed), spec)
        actions = (*self.task.actions, FALLBACK)
        features = self.task.encoder.features if family == "mountain_car" else 0
        feedback = self.task.feedback if family == "mountain_car" else ()
        self.interface = EnvelopeInterface(spec.horizon, FALLBACK, actions, actions, features, feedback,
                                           fixed_retreat=spec.baseline,
                                           early_exit_floor=1.0 if spec.qualified or regime == "misdeclared" else None,
                                           terminal_rewards_only=True)
        self.regime, self.switch, self.baseline = regime, switch, spec.baseline
        self.spent = self.blocked = 0
        self.start = self.mixed_start = None
