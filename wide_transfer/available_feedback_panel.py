"""Native wiring, contact locomotion, and partially observed cooperative foraging."""

from functools import cache
from itertools import product
from random import Random

import numpy as np

from wide_transfer.envelope_learner import EnvelopeInterface
from wide_transfer.envelope_panel import OUTSIDE, EnvelopeEpisodes, Family
from wide_transfer.panel import FALLBACK, REGIMES
from wide_transfer.typed_portfolio import NumericalTokens


WIRE_SIZE, FORAGE_SIZE, FORAGE_VIEW = 5, 7, 2
WIRE_GOAL_DEADLINE = 14
SLIP = 0.15
WALK_PROGRESS, WALK_CHANGED_PROGRESS, WALK_TORQUE = 2.5, 3.5, 0.8
FORAGE_DISCOUNT_PROB, FORAGE_DISCOUNT = 0.20, 0.75
FAMILIES = {"connector": Family(32), "bipedal_walker": Family(160), "level_foraging": Family(80),
            "walker_unprotected": Family(160, qualified=False)}


def regimes(family):
    return REGIMES if FAMILIES[family].qualified else OUTSIDE


def oracle_upper(family, _regime, _draw):
    floor = FAMILIES[family].baseline
    if family == "level_foraging":
        return floor + (1 - floor) * (1 - FORAGE_DISCOUNT_PROB * (1 - FORAGE_DISCOUNT))
    return 1.0


@cache
def cooperative_task(name, horizon):
    import jax

    if name == "connector":
        from jumanji.environments.routing.connector.env import Connector
        from jumanji.environments.routing.connector.generator import RandomWalkGenerator

        native = Connector(RandomWalkGenerator(WIRE_SIZE, 2), time_limit=horizon)
    else:
        from jumanji.environments.routing.lbf.env import LevelBasedForaging
        from jumanji.environments.routing.lbf.generator import RandomGenerator

        generator = RandomGenerator(FORAGE_SIZE, num_agents=2, num_food=2, fov=FORAGE_VIEW, force_coop=True)
        native = LevelBasedForaging(generator, time_limit=horizon)
    return native, jax.jit(native.reset), jax.jit(native.step), jax.random.PRNGKey


class Cooperative:
    def __init__(self, rng, spec, name, width):
        self.rng, self.floor = rng, spec.baseline
        self.slips = Random(rng.getrandbits(64))
        self.payoffs = Random(rng.getrandbits(64))
        self.native, self.restart, self.interact, self.make_key = cooperative_task(name, spec.horizon)
        self.encoder = NumericalTokens(np.full(width, -np.inf), np.full(width, np.inf))

    def reset(self, regime, active):
        self.encoder.reset()
        self.key = self.make_key(np.uint32(self.rng.getrandbits(32)))
        self.state, timestep = self.restart(self.key)
        return self.read(timestep.observation, regime == "observation" and active)

    def transition(self, index, regime, active):
        command = self.actions[index]
        if regime == "actions" and active:
            command = self.remap(command)
        if regime == "dynamics" and active:
            command = tuple(0 if self.slips.random() < SLIP else move for move in command)
        self.state, timestep = self.interact(self.state, np.asarray(command, dtype=np.int32))
        return timestep

    def close(self):
        pass


class ConnectorTask(Cooperative):
    actions = tuple(product(range(5), repeat=2))

    def __init__(self, rng, spec):
        super().__init__(rng, spec, "connector", WIRE_SIZE ** 2 + 10)

    @staticmethod
    def remap(command):
        opposite = (0, 3, 4, 1, 2)
        return tuple(opposite[move] for move in reversed(command))

    def read(self, observation, masked):
        grid = np.asarray(observation.grid)
        if masked:
            grid = grid.copy()
            grid[::2] = -1
        return self.encoder.read(np.r_[grid.ravel(), np.ravel(observation.action_mask)], revision=masked)

    def step(self, index, regime, active):
        timestep = self.transition(index, regime, active)
        altered = regime == "objective" and active
        success = int(timestep.extras["num_connections"]) == 2 and (
            not altered or int(self.state.step_count) <= WIRE_GOAL_DEADLINE)
        done = bool(timestep.last()) or (altered and int(self.state.step_count) >= WIRE_GOAL_DEADLINE)
        payout = 1.0 if success else self.floor if done else 0.0
        return self.read(timestep.observation, regime == "observation" and active), payout, done or success


class ForageTask(Cooperative):
    actions = (*product(range(5), repeat=2), (5, 0), (0, 5), (5, 5))

    def __init__(self, rng, spec):
        super().__init__(rng, spec, "level_foraging", 36)

    @staticmethod
    def remap(command):
        opposite = (0, 2, 1, 4, 3, 5)
        return tuple(opposite[move] for move in reversed(command))

    def read(self, observation, masked):
        views = np.asarray(observation.agents_view)
        if masked:
            views = views.copy()
            views[1] = -1
        return self.encoder.read(np.r_[views.ravel(), np.ravel(observation.action_mask)], revision=masked)

    def step(self, index, regime, active):
        timestep = self.transition(index, regime, active)
        need = 2 if regime == "objective" and active else 1
        success = int(np.asarray(self.state.food_items.eaten).sum()) >= need
        done = bool(timestep.last())
        if success:
            gain = FORAGE_DISCOUNT if self.payoffs.random() < FORAGE_DISCOUNT_PROB else 1.0
            payout = self.floor + (1 - self.floor) * gain
        else:
            payout = self.floor if done else 0.0
        return self.read(timestep.observation, regime == "observation" and active), payout, done or success


class WalkerTask:
    actions = np.asarray([(0.0,) * 4, *product((-.65, .65), repeat=4),
                          *(axis * strength for axis in np.eye(4) for strength in (-1.0, 1.0))], dtype=np.float32)
    feedback = tuple((17 + 2 * axis, 18 + 2 * axis) for axis in range(4))

    def __init__(self, rng, spec):
        import gymnasium as gym

        self.rng, self.floor, self.protected, self.horizon = rng, spec.baseline, spec.qualified, spec.horizon
        self.env = gym.make("BipedalWalker-v3", hardcore=False, max_episode_steps=spec.horizon)
        self.encoder = NumericalTokens(self.env.observation_space.low, self.env.observation_space.high)

    def read(self, observation, masked):
        self.native_observation = observation
        if masked:
            observation = observation.copy()
            observation[[1, 2, 3, 5, 7, 10, 12, *range(14, 24)]] = 0
        return self.encoder.read(observation, revision=masked)

    def reset(self, regime, active):
        self.encoder.reset()
        self.steps = 0
        observation, _ = self.env.reset(seed=self.rng.getrandbits(32))
        self.origin = float(self.env.unwrapped.hull.position.x)
        return self.read(observation, regime == "observation" and active)

    def step(self, index, regime, active):
        command = self.actions[index]
        if regime == "actions" and active:
            command = command[[2, 3, 0, 1]]
        if regime == "dynamics" and active:
            command = WALK_TORQUE * command
        observation, _, terminated, truncated, _ = self.env.step(command)
        self.steps += 1
        advance = float(self.env.unwrapped.hull.position.x) - self.origin
        target = WALK_CHANGED_PROGRESS if regime == "objective" and active else WALK_PROGRESS
        success = advance >= target and not terminated
        done = terminated or truncated or self.steps >= self.horizon
        payout = 1.0 if success else self.floor if done and (self.protected or not terminated) else 0.0
        return self.read(observation, regime == "observation" and active), payout, done or success

    def close(self):
        self.env.close()


class AvailableEpisodes(EnvelopeEpisodes):
    def __init__(self, family, regime, switch, seed):
        spec = FAMILIES[family]
        constructor = {"connector": ConnectorTask, "bipedal_walker": WalkerTask, "level_foraging": ForageTask,
                       "walker_unprotected": WalkerTask}[family]
        self.task = constructor(Random(seed), spec)
        actions = (*range(len(self.task.actions)), FALLBACK)
        floor = spec.baseline if spec.qualified or regime == "misdeclared" else None
        self.interface = EnvelopeInterface(spec.horizon, FALLBACK, actions, actions, self.task.encoder.features,
                                           getattr(self.task, "feedback", ()), fixed_retreat=spec.baseline,
                                           early_exit_floor=floor, terminal_rewards_only=True)
        self.regime, self.switch, self.baseline = regime, switch, spec.baseline
        self.spent = self.blocked = 0
        self.start = self.mixed_start = None
