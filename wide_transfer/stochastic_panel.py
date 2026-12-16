"""Procedural mazes, fluid locomotion, and absorbing losses for the tenth panel."""

from collections import deque
from dataclasses import replace
from functools import cache
from random import Random

import numpy as np

from wide_transfer.encoding import category, mesh
from wide_transfer.envelope_learner import EnvelopeInterface
from wide_transfer.envelope_panel import OUTSIDE, EnvelopeEpisodes, Family
from wide_transfer.panel import FALLBACK, REGIMES
from wide_transfer.spatial_goal import SpatialToken
from wide_transfer.typed_portfolio import NumericalTokens


FAMILIES = {"maze": Family(96), "swimmer": Family(220), "snake": Family(48, qualified=False)}


def regimes(family):
    return REGIMES if FAMILIES[family].qualified else OUTSIDE


@cache
def maze_kernel(horizon):
    import jax
    from jumanji.environments.routing.maze.env import Maze
    from jumanji.environments.routing.maze.generator import RandomGenerator
    from jumanji.environments.routing.maze.types import Position

    env = Maze(generator=RandomGenerator(num_rows=7, num_cols=7), time_limit=horizon)
    return jax.jit(env.reset), jax.jit(env.step), jax.jit(env._compute_action_mask), jax.random.PRNGKey, Position


def connected_cells(walls, start):
    visited = {start: 0}
    queue = deque((start,))
    while queue:
        x, y = queue.popleft()
        for i, j in ((x - 1, y), (x, y + 1), (x + 1, y), (x, y - 1)):
            if 0 <= i < walls.shape[0] and 0 <= j < walls.shape[1] and not walls[i, j] and (i, j) not in visited:
                visited[i, j] = visited[x, y] + 1
                queue.append((i, j))
    return visited


class MazeEpisodes:
    actions = tuple(range(4))

    def __init__(self, source, spec):
        restart, self.interact, self.mask, key, self.position = maze_kernel(spec.horizon)
        layout_seed = Random(f"maze-layout:{source.partition(':')[2] or source}").getrandbits(32)
        self.template, _ = restart(key(np.uint32(layout_seed)))
        self.rng, self.horizon = Random(source), spec.horizon
        self.board = np.asarray(self.template.walls, dtype=np.int32)
        self.goal = tuple(map(int, self.template.target_position))
        distance = connected_cells(self.board, self.goal)
        self.alternate = max(distance, key=lambda cell: (distance[cell], cell))
        self.starts = sorted(set(distance) - {self.goal, self.alternate})
        self.views = {}

    def read(self, regime, active):
        masked = regime == "observation" and active
        position = tuple(map(int, self.state.agent_position))
        key = (position, masked)
        if key not in self.views:
            board = self.board.copy()
            if masked:
                board[1::2, :] = -1
            board[position] = 2
            self.views[key] = SpatialToken(category(board), board)
        return self.views[key]

    def target(self, regime, active):
        cell = self.alternate if regime == "objective" and active else self.goal
        return self.position(*map(np.int32, cell))

    def reset(self, regime, active):
        agent = self.position(*map(np.int32, self.rng.choice(self.starts)))
        self.state = replace(self.template, agent_position=agent, target_position=self.target(regime, active),
                             action_mask=self.mask(self.template.walls, agent))
        self.redirected = regime == "objective" and active
        return self.read(regime, active)

    def step(self, action, regime, active):
        if regime == "objective" and active and not self.redirected:
            self.state = replace(self.state, target_position=self.target(regime, active))
            self.redirected = True
        if regime == "dynamics" and active and self.rng.random() < .12:
            action = self.rng.randrange(len(self.actions))
        if regime == "actions" and active:
            action = (action + 1) % len(self.actions)
        self.state, result = self.interact(self.state, np.int32(action))
        return self.read(regime, active), float(result.reward), bool(result.last())

    def close(self):
        pass


class Swimmer:
    def __init__(self, source, spec):
        from dm_control import suite

        self.rng = Random(source)
        self.env = suite.load("swimmer", "swimmer6", task_kwargs={"random": self.rng.getrandbits(32)})
        space = self.env.action_spec()
        self.controls = mesh(np.broadcast_to(space.minimum, space.shape), np.broadcast_to(space.maximum, space.shape))
        self.actions = tuple(range(len(self.controls)))
        size = sum(int(np.prod(field.shape)) for field in self.env.observation_spec().values())
        self.encoder = NumericalTokens(np.full(size, -np.inf), np.full(size, np.inf))
        self.feedback = tuple((min(self.actions, key=lambda a: self.controls[a][axis]),
                               max(self.actions, key=lambda a: self.controls[a][axis])) for axis in range(self.controls[0].size))
        self.density = self.env.physics.model.opt.density
        self.horizon = spec.horizon

    def read(self, observation, regime, active):
        masked = regime == "observation" and active
        values = [np.zeros_like(value) if masked and name == "body_velocities" else value
                  for name, value in observation.items()]
        return self.encoder.read(np.concatenate(values), revision=masked)

    def place_target(self, position):
        physics = self.env.physics
        physics.named.model.geom_pos["target", :2] = position
        physics.named.model.light_pos["target_light", :2] = position
        physics.forward()

    def reset(self, regime, active):
        self.env.task.random.seed(self.rng.getrandbits(32))
        self.encoder.reset()
        self.env.reset()
        physics = self.env.physics
        target = physics.named.model.geom_pos["target", :2].copy()
        radius = np.linalg.norm(target)
        if radius > .60:
            target *= .60 / radius
        self.nominal_target = target
        self.moved = regime == "objective" and active
        self.place_target((-target[1], target[0]) if self.moved else target)
        return self.read(self.env.task.get_observation(physics), regime, active)

    def step(self, action, regime, active):
        if regime == "objective" and active and not self.moved:
            x, y = self.nominal_target
            self.place_target((-y, x))
            self.moved = True
        shifted = regime == "dynamics" and active
        self.env.physics.model.opt.density = (1.4 if shifted else 1.0) * self.density
        control = self.controls[action]
        if shifted and self.rng.random() < .05:
            control = np.zeros_like(control)
        if regime == "actions" and active:
            control = np.roll(control, 1)
        result = self.env.step(control)
        success = float(result.reward) >= 1.0
        return self.read(result.observation, regime, active), float(success), bool(success or result.last())

    def close(self):
        self.env.close()


@cache
def snake_kernel(horizon):
    import jax
    from jumanji.environments.routing.snake.env import Snake

    env = Snake(num_rows=6, num_cols=6, time_limit=horizon)
    return jax.jit(env.reset), jax.jit(env.step), jax.random.PRNGKey


class SnakeEpisodes:
    actions = tuple(range(4))

    def __init__(self, source, spec):
        self.restart, self.interact, self.key = snake_kernel(spec.horizon)
        self.rng = Random(source)

    def read(self, observation):
        board = np.asarray(observation.grid, dtype=np.int32)
        return SpatialToken(category(board), board)

    def reset(self, regime, active):
        self.state, result = self.restart(self.key(np.uint32(self.rng.getrandbits(32))))
        return self.read(result.observation)

    def step(self, action, regime, active):
        self.state, result = self.interact(self.state, np.int32(action))
        fruit = bool(result.reward)
        return self.read(result.observation), float(fruit), fruit or bool(result.last())

    def close(self):
        pass


class StochasticEpisodes(EnvelopeEpisodes):
    def __init__(self, family, regime, switch, source):
        spec = FAMILIES[family]
        construct = {"maze": MazeEpisodes, "swimmer": Swimmer, "snake": SnakeEpisodes}
        self.task = construct[family](source, spec)
        actions = (*self.task.actions, FALLBACK)
        features = self.task.encoder.features if family == "swimmer" else 0
        feedback = self.task.feedback if family == "swimmer" else ()
        self.interface = EnvelopeInterface(spec.horizon, FALLBACK, actions, actions, features, feedback,
                                           fixed_retreat=spec.baseline,
                                           early_exit_floor=1.0 if spec.qualified or regime == "misdeclared" else None,
                                           terminal_rewards_only=True)
        self.regime, self.switch, self.baseline = regime, switch, spec.baseline
        self.spent = self.blocked = 0
        self.start = self.mixed_start = None
