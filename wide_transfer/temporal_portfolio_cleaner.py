"""Jumanji joint cleaning with charged, sparse terminal objectives."""

from collections import deque
from functools import cache
from itertools import product
from random import Random

import numpy as np

from wide_transfer.typed_portfolio import NumericalTokens


ROWS, COLS, AGENTS, HORIZON = 5, 5, 2, 49
DIRTY, WALL = 0, 2
MOVES = ((-1, 0), (0, 1), (1, 0), (0, -1))
JOINT = tuple(product(range(len(MOVES)), repeat=AGENTS))
REMAP = 5


@cache
def simulator():
    import jax
    from jumanji.environments import Cleaner
    from jumanji.environments.routing.cleaner.generator import RandomGenerator

    native = Cleaner(generator=RandomGenerator(ROWS, COLS, AGENTS), time_limit=HORIZON - 1)
    return jax.jit(native.reset), jax.jit(native.step)


class Cleaner:
    actions = tuple(range(len(JOINT)))

    def __init__(self, rng, spec):
        self.rng, self.floor = rng, spec.baseline
        width = ROWS * COLS + 2 * AGENTS
        self.encoder = NumericalTokens(np.full(width, -np.inf), np.full(width, np.inf))
        self.reset_native, self.step_native = simulator()

    def read(self, law):
        grid = np.array(self.state.grid, dtype=int, copy=True)
        if law == "observation":
            visible = grid[:, 1::2]
            visible[visible != WALL] = -1
        return self.encoder.read(np.r_[grid.ravel(), np.asarray(self.state.agents_locations).ravel()], revision=law == "observation")

    def reset(self, regime, active):
        import jax

        self.state, _ = self.reset_native(jax.random.PRNGKey(self.rng.getrandbits(32)))
        self.noise = Random(self.rng.getrandbits(64))
        self.encoder.reset()
        return self.read(regime if active else "stationary")

    def step(self, command, regime, active):
        law = regime if active else "stationary"
        index = (command + REMAP) % len(JOINT) if law == "actions" else command
        selected = list(JOINT[index])
        prior_mask = np.asarray(self.state.action_mask)
        if law == "dynamics" and self.noise.random() < .12:
            selected[1] = self.noise.choice(np.flatnonzero(prior_mask[1]).tolist()) if prior_mask[1].any() else selected[1]
        valid = all(prior_mask[agent, move] for agent, move in enumerate(selected))
        self.state, result = self.step_native(self.state, np.asarray(selected, dtype=np.int32))
        grid = np.asarray(self.state.grid)
        target = grid[:, COLS // 2:] if law == "objective" else grid
        won = valid and not (target == DIRTY).any()
        done = bool(won or result.last())
        return self.read(law), (1. if won else self.floor) if done else 0., done

    def close(self):
        pass


def routes(grid, start):
    result = {start: (0, None)}
    queue = deque((start,))
    while queue:
        cell = queue.popleft()
        length, first = result[cell]
        for action, (dr, dc) in enumerate(MOVES):
            r, c = cell[0] + dr, cell[1] + dc
            next_cell = r, c
            if 0 <= r < ROWS and 0 <= c < COLS and grid[next_cell] != WALL and next_cell not in result:
                result[next_cell] = (length + 1, action if first is None else first)
                queue.append(next_cell)
    return result


class CleanerWitness:
    def __init__(self, task, regime):
        self.task, self.regime = task, regime

    def action(self):
        board = np.asarray(self.task.state.grid)
        agents = np.asarray(self.task.state.agents_locations)
        targets = [tuple(cell) for cell in np.argwhere(board == DIRTY)
                   if self.regime != "objective" or cell[1] >= COLS // 2]
        mask = np.asarray(self.task.state.action_mask)
        maps = [routes(board, tuple(agent)) for agent in agents]
        if len(targets) >= AGENTS:
            choices = product(targets, repeat=AGENTS)
            assignment = min((pair for pair in choices if len(set(pair)) == AGENTS),
                             key=lambda pair: (max(route[cell][0] for route, cell in zip(maps, pair, strict=True)),
                                               sum(route[cell][0] for route, cell in zip(maps, pair, strict=True))))
        else:
            assignment = tuple(targets[0] if targets else tuple(agent) for agent in agents)
        moves = tuple(route[cell][1] if route[cell][1] is not None else int(np.flatnonzero(valid)[0])
                      for route, cell, valid in zip(maps, assignment, mask, strict=True))
        index = JOINT.index(moves)
        return (index - REMAP) % len(JOINT) if self.regime == "actions" else index
