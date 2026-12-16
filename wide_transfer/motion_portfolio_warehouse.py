"""Native two-robot warehouse delivery with sparse terminal payout."""

from collections import deque
from functools import cache
from itertools import product
from random import Random

import numpy as np

from wide_transfer.typed_portfolio import NumericalTokens


ROWS, COLS, AGENTS, HORIZON = 5, 10, 2, 57
NOOP, FORWARD, LEFT, RIGHT, LOAD = range(5)
MOVES = ((-1, 0), (0, 1), (1, 0), (0, -1))
JOINT = tuple(product(range(5), repeat=AGENTS))
REMAP, STALL = 7, .12


@cache
def simulator():
    import jax
    from jumanji.environments import RobotWarehouse
    from jumanji.environments.routing.robot_warehouse.generator import RandomGenerator

    generator = RandomGenerator(shelf_rows=1, shelf_columns=3, column_height=2, num_agents=AGENTS,
                                sensor_range=1, request_queue_size=2)
    native = RobotWarehouse(generator=generator, time_limit=HORIZON - 1)
    bays = tuple(sorted((int(row), int(col)) for col, row in native.goals))
    return jax.jit(native.reset), jax.jit(native.step), bays


def positions(state):
    agents = state.agents
    return tuple(zip(np.asarray(agents.position.x).tolist(), np.asarray(agents.position.y).tolist(), strict=True))


class Warehouse:
    actions = tuple(range(len(JOINT)))

    def __init__(self, rng, spec):
        self.rng, self.floor = rng, spec.baseline
        width = ROWS * COLS + 4 * AGENTS
        self.encoder = NumericalTokens(np.full(width, -np.inf), np.full(width, np.inf))
        self.reset_native, self.step_native, self.bays = simulator()

    def read(self, law):
        shelves = np.asarray(self.state.grid[0])
        visible = (shelves > 0).astype(int)
        if law != "observation":
            visible[np.isin(shelves, np.asarray(self.state.request_queue) + 1)] = 2
        agents = self.state.agents
        actors = np.c_[positions(self.state), np.asarray(agents.direction), np.asarray(agents.is_carrying)]
        return self.encoder.read(np.r_[visible.ravel(), actors.ravel()], revision=law == "observation")

    def reset(self, regime, active):
        import jax

        self.state, _ = self.reset_native(jax.random.PRNGKey(self.rng.getrandbits(32)))
        self.noise = Random(self.rng.getrandbits(64))
        self.encoder.reset()
        return self.read(regime if active else "stationary")

    def step(self, command, regime, active):
        law = regime if active else "stationary"
        index = (command + REMAP) % len(JOINT) if law == "actions" else command
        selected = JOINT[index]
        if law == "dynamics":
            selected = tuple(NOOP if self.noise.random() < STALL else move for move in selected)
        requested = set(np.asarray(self.state.request_queue).tolist())
        self.state, result = self.step_native(self.state, np.asarray(selected, dtype=np.int32))
        done = bool(result.last() or result.reward > 0)
        goals = self.bays[:1] if law == "objective" else self.bays
        grid = np.asarray(self.state.grid[0])
        delivered = bool(result.reward > 0) and any(int(grid[bay]) - 1 in requested for bay in goals)
        won = delivered and len(set(positions(self.state))) == AGENTS
        return self.read(law), (1. if won else self.floor) if done else 0., done

    def close(self):
        pass


def routes(start, blocked):
    queue = deque((start,))
    paths = {start: ()}
    while queue:
        pose = queue.popleft()
        row, col, direction = pose
        dr, dc = MOVES[direction]
        next_moves = [(LEFT, (row, col, (direction - 1) % len(MOVES))),
                      (RIGHT, (row, col, (direction + 1) % len(MOVES)))]
        cell = row + dr, col + dc
        if 0 <= cell[0] < ROWS and 0 <= cell[1] < COLS and cell not in blocked:
            next_moves.append((FORWARD, (*cell, direction)))
        for move, next_pose in next_moves:
            if next_pose not in paths:
                paths[next_pose] = (*paths[pose], move)
                queue.append(next_pose)
    return paths


def to_bay(start, blocked, goals):
    return min((path for pose, path in routes(start, blocked).items() if pose[:2] in goals), key=len, default=None)


class WarehouseWitness:
    def __init__(self, task, law):
        self.task, self.law = task, law

    def action(self):
        task, law = self.task, self.law
        state = task.state
        shelves = np.asarray(state.grid[0])
        occupied = {tuple(cell) for cell in np.argwhere(shelves > 0)}
        requested = {tuple(cell) for cell in np.argwhere(np.isin(shelves, np.asarray(state.request_queue) + 1))}
        places = positions(state)
        goals = task.bays[:1] if law == "objective" else task.bays
        other_bays = set(task.bays) - set(goals)
        carrying = np.asarray(state.agents.is_carrying)
        options = []
        for agent, cell in enumerate(places):
            other = places[1 - agent]
            start = (*cell, int(state.agents.direction[agent]))
            if carrying[agent]:
                path = to_bay(start, (occupied - {cell}) | {other} | other_bays, goals)
                if path:
                    options.append((len(path), agent, path[0]))
                continue
            if any(carrying):
                continue
            for pose, prefix in routes(start, {other}).items():
                if pose[:2] in requested:
                    path = to_bay(pose, (occupied - {pose[:2]}) | {other} | other_bays, goals)
                    if path is not None:
                        plan = (*prefix, LOAD, *path)
                        options.append((len(plan), agent, plan[0]))

        moves = [NOOP] * AGENTS
        if options:
            _, agent, command = min(options)
            moves[agent] = command
        else:
            # Clear a bay or aisle that is blocked by the parked robot.
            for agent in range(AGENTS):
                available = np.asarray(state.action_mask[agent])
                if not carrying[agent]:
                    r, c = places[agent]
                    dr, dc = MOVES[int(state.agents.direction[agent])]
                    can_clear = available[FORWARD] and (r + dr, c + dc) != places[1 - agent]
                    moves[agent] = FORWARD if can_clear else RIGHT
                    break
        index = JOINT.index(tuple(moves))
        return (index - REMAP) % len(JOINT) if law == "actions" else index
