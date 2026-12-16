"""Evaluate the pinned CayleyPy Hungarian-rings generators with repeated labels."""

from collections import defaultdict, deque
from functools import cache
from random import Random

import numpy as np

from wide_transfer.encoding import category
from wide_transfer.spatial_goal import SpatialToken


HORIZON = 80
DEPTHS = (3, 5, 7, 9, 11)
MASKED = (1, 4, 6, 8)

# Symmetric (6, 2, 6, 2) generators in CayleyPy d4e42c1a, under the MIT license.
LEFT = (1, 2, 3, 4, 5, 0, 6, 7, 8, 9)
RIGHT = (6, 1, 9, 3, 4, 5, 7, 8, 2, 0)
MOVES = (LEFT, RIGHT, tuple(np.argsort(LEFT).tolist()), tuple(np.argsort(RIGHT).tolist()))
TARGET = (0, 0, 0, 1, 1, 1, 2, 2, 3, 3)


def move(board, action):
    return tuple(board[index] for index in MOVES[action])


ALTERNATE = move(move(TARGET, 0), 1)


@cache
def distances(target):
    known = {target: 0}
    frontier = deque((target,))
    while frontier:
        board = frontier.popleft()
        for action in range(len(MOVES)):
            neighbor = move(board, action)
            if neighbor not in known:
                known[neighbor] = known[board] + 1
                frontier.append(neighbor)
    return known


@cache
def starting_layers():
    layers = defaultdict(list)
    for board, depth in distances(TARGET).items():
        if board != ALTERNATE and depth in DEPTHS:
            layers[depth].append(board)
    if any(not layers[depth] for depth in DEPTHS):
        raise ValueError("a registered ring reset layer is empty")
    return tuple(tuple(sorted(layers[depth])) for depth in DEPTHS)


class HungarianRings:
    actions = tuple(range(len(MOVES)))

    def __init__(self, source):
        self.rng = Random(source)
        self.cache = {}

    def read(self, regime, active):
        board = self.board
        if regime == "observation" and active:
            board = tuple(-1 if index in MASKED else label for index, label in enumerate(board))
        if board not in self.cache:
            if len(self.cache) >= 8192:
                self.cache.clear()
            self.cache[board] = SpatialToken(category(board), np.asarray([board], dtype=np.int32))
        return self.cache[board]

    def reset(self, regime, active):
        self.board = self.rng.choice(self.rng.choice(starting_layers()))
        return self.read(regime, active)

    def step(self, action, regime, active):
        if regime == "dynamics" and active and self.rng.random() < 0.12:
            action = self.rng.randrange(len(MOVES))
        if regime == "actions" and active:
            action = (action + 1) % len(MOVES)
        self.board = move(self.board, action)
        target = ALTERNATE if regime == "objective" and active else TARGET
        success = self.board == target
        return self.read(regime, active), float(success), success

    def close(self):
        pass
