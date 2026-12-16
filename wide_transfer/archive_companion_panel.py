"""Expose the published CayleyPy TopSpin graph through a protected interface."""

from collections import deque
from functools import cache
from random import Random

import numpy as np

from wide_transfer.encoding import category
from wide_transfer.envelope_learner import EnvelopeInterface
from wide_transfer.envelope_panel import EnvelopeEpisodes, Family
from wide_transfer.panel import FALLBACK, REGIMES
from wide_transfer.spatial_goal import SpatialToken


# CayleyPy PermutationGroups.top_spin(8, 4), pinned in the companion protocol.
MOVES = ((1, 2, 3, 4, 5, 6, 7, 0), (7, 0, 1, 2, 3, 4, 5, 6), (3, 2, 1, 0, 4, 5, 6, 7))
IDENTITY = tuple(range(8))
HORIZON = 72
FAMILY = "top_spin"
FAMILIES = {FAMILY: Family(HORIZON)}
RESET_DEPTHS = (2, 4, 6, 8, 10)


def regimes(family):
    if family != FAMILY:
        raise ValueError(f"unregistered companion family: {family}")
    return REGIMES


def moved(board, command):
    return tuple(board[i] for i in MOVES[command])


@cache
def distances(target):
    level = {target: 0}
    todo = deque((target,))
    while todo:
        board = todo.popleft()
        for action in range(len(MOVES)):
            following = moved(board, action)
            if following not in level:
                level[following] = level[board] + 1
                todo.append(following)
    return level


@cache
def reset_boards():
    level = distances(IDENTITY)
    return tuple(tuple(sorted(board for board, value in level.items() if value == depth and board != TopSpin.alternate))
                 for depth in RESET_DEPTHS)


class TopSpin:
    actions = tuple(range(len(MOVES)))
    alternate = moved(moved(IDENTITY, 0), 2)

    def __init__(self, source):
        self.rng = Random(source)
        self.tokens = {}

    def read(self, regime, active):
        board = self.board
        if regime == "observation" and active:
            board = tuple(-1 if position in (1, 3, 5) else value for position, value in enumerate(board))
        if board not in self.tokens:
            if len(self.tokens) == 8192:
                self.tokens.clear()
            self.tokens[board] = SpatialToken(category(board), np.asarray([board], dtype=np.int32))
        return self.tokens[board]

    def reset(self, regime, active):
        self.board = self.rng.choice(self.rng.choice(reset_boards()))
        self.age = 0
        return self.read(regime, active)

    def step(self, command, regime, active):
        if regime == "dynamics" and active and self.rng.random() < 0.12:
            command = self.rng.randrange(len(self.actions))
        if regime == "actions" and active:
            command = (command + 1) % len(self.actions)
        self.board = moved(self.board, command)
        self.age += 1
        target = self.alternate if regime == "objective" and active else IDENTITY
        success = self.board == target
        return self.read(regime, active), float(success), success or self.age >= HORIZON

    def close(self):
        pass


class TopSpinEpisodes(EnvelopeEpisodes):
    def __init__(self, family, regime, switch, source):
        spec = FAMILIES[family]
        self.task = TopSpin(source)
        actions = (*self.task.actions, FALLBACK)
        self.interface = EnvelopeInterface(spec.horizon, FALLBACK, actions, actions, fixed_retreat=spec.baseline,
                                           early_exit_floor=1.0, terminal_rewards_only=True)
        self.regime, self.switch, self.baseline = regime, switch, spec.baseline
        self.spent = self.blocked = 0
        self.start = self.mixed_start = None
