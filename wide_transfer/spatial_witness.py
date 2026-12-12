"""Independent feasible full-state controls for the ninth panel."""

import argparse
from collections import deque
from functools import cache
from pathlib import Path
from statistics import mean

import numpy as np

from confirmatory.study import write_csv
from online_study.learning import Representation
from wide_transfer.core import episode
from wide_transfer.spatial_panel import FAMILIES, SpatialEpisodes, regimes


DRAWS = range(952000, 952032)
QUALIFYING = tuple(family for family, spec in FAMILIES.items() if spec.qualified)


@cache
def puzzle_moves():
    from jumanji.environments.logic.sliding_tile_puzzle.constants import MOVES

    neighbors = []
    for cell in range(9):
        x, y = divmod(cell, 3)
        positions = [(x + int(dx), y + int(dy)) for dx, dy in np.asarray(MOVES)]
        neighbors.append(tuple(i * 3 + j if 0 <= i < 3 and 0 <= j < 3 else cell for i, j in positions))
    return tuple(neighbors)


@cache
def puzzle_distances(target):
    seen = {target: 0}
    pending = deque((target,))
    while pending:
        board = pending.popleft()
        distance = seen[board] + 1
        for successor in next_boards(board):
            if successor not in seen:
                seen[successor] = distance
                pending.append(successor)
    return seen


def next_boards(board):
    empty = board.index(0)
    for position in puzzle_moves()[empty]:
        neighbor = list(board)
        neighbor[empty], neighbor[position] = neighbor[position], neighbor[empty]
        yield tuple(neighbor)


def left_goal_route(native, horizon):
    position = np.full(2 * horizon, native.state[0], dtype=np.float64)
    velocity = np.full_like(position, native.state[1])
    transitions = np.tile(np.arange(horizon), 2)
    left_first = np.repeat((False, True), horizon)
    for time in range(horizon - 1):
        left = left_first == (time < transitions)
        force = np.where(left, -native.power, native.power)
        velocity = np.clip(velocity + force - 0.0025 * np.cos(3 * position), -native.max_speed, native.max_speed)
        position = np.clip(position + velocity, native.min_position, native.max_position)
        velocity[(position == native.min_position) & (velocity < 0)] = 0
        hit = np.flatnonzero((position <= -1.10) & (velocity < 0))
        if len(hit):
            choice = int(hit[0])
            return tuple(bool(left_first[choice]) == (index < transitions[choice]) for index in range(time + 1))
    return ()


class Witness:
    representation = Representation()

    def __init__(self, world, family):
        self.world, self.family = world, family
        self.fallback = world.interface.fallback
        self.guards, self.table = {}, {}
        self.route = ()
        if family == "sliding_tiles":
            goal = tuple(world.task.alternate.ravel().tolist()) if world.regime == "objective" else (*range(1, 9), 0)
            self.distance = puzzle_distances(goal)

    def action(self, context, remaining, abort=False):
        if abort or remaining <= 1:
            return self.fallback
        task, mode = self.world.task, self.world.regime
        if self.family == "sliding_tiles":
            board = tuple(np.asarray(task.state.puzzle).ravel().tolist())
            options = tuple(next_boards(board))
            action = min(range(len(options)), key=lambda a: self.distance[options[a]])
            return (action + 2) % len(options) if mode == "actions" else action
        native = task.env.unwrapped
        _, velocity = native.state
        low, high = task.feedback[0]
        if mode == "objective":
            if remaining == self.world.interface.horizon:
                self.route = left_goal_route(native, remaining)
            elapsed = self.world.interface.horizon - remaining
            if elapsed < len(self.route):
                return low if self.route[elapsed] else high
        toward_left = velocity < 0
        if mode == "actions":
            toward_left = not toward_left
        return low if toward_left else high


def score(family, regime, draw):
    world = SpatialEpisodes(family, regime, 0, f"native-witness-nine:{family}:{draw}")
    try:
        trial = episode(world, world.interface.horizon + 1, Witness(world, family))
        return trial.returned, world.spent
    finally:
        world.close()


def analyze(family, output):
    rows = []
    for regime in regimes(family):
        values, interactions = zip(*(score(family, regime, draw) for draw in DRAWS), strict=True)
        rows.append(dict(family=family, regime=regime, draws=len(values), success=sum(value == 1 for value in values),
                         value=mean(values), interactions=mean(interactions)))
    output.mkdir(parents=True, exist_ok=True)
    write_csv(output / "spatial-witness.csv", rows)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--family", choices=QUALIFYING, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    analyze(args.family, args.output)
