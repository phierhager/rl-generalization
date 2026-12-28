"""Native Dots and Boxes with irreversible edge choices and exact scoring."""

from functools import cache

import numpy as np

from wide_transfer.envelope_panel import OUTSIDE
from wide_transfer.typed_portfolio import NumericalTokens


COLS, HORIZON, REMAP = 3, 11, 3
ACTIONS = tuple(range(3 * COLS + 1))
BOARD = (1 << len(ACTIONS)) - 1
BOXES = tuple(sum(1 << edge for edge in (i, COLS + i, 2 * COLS + i, 2 * COLS + i + 1)) for i in range(COLS))


@cache
def game():
    import pyspiel

    return pyspiel.load_game("dots_and_boxes", {"num_rows": 1, "num_cols": COLS})


def legal(board):
    return tuple(action for action in ACTIONS if not board & (1 << action))


def completion(board, action):
    next_board = board | (1 << action)
    return sum(1 << i for i, mask in enumerate(BOXES) if next_board & mask == mask and board & mask != mask)


def step(board, first, second, player, action):
    collected = completion(board, action)
    first |= collected if player == 0 else 0
    second |= collected if player == 1 else 0
    return board | (1 << action), first, second, player if collected else 1 - player


def bids(board, law):
    actions = legal(board)
    weights = tuple(4 if law == "dynamics" and completion(board, action) else 1 for action in actions)
    total = sum(weights)
    return tuple((action, weight / total) for action, weight in zip(actions, weights, strict=True))


def won(first, second, law):
    majority = first.bit_count() > second.bit_count()
    return majority and (law != "objective" or bool(first & (1 << (COLS - 1))))


@cache
def optimum(board, first, second, player, law):
    if board == BOARD:
        return float(won(first, second, law)), None
    if player == 1:
        value = sum(probability * optimum(*step(board, first, second, player, action), law)[0]
                    for action, probability in bids(board, law))
        return value, None
    return max((optimum(*step(board, first, second, player, key), law)[0], key) for key in legal(board))


def exact_payout(law, floor):
    return floor + (1 - floor) * optimum(0, 0, 0, 0, law)[0]


class DotsAndBoxes:
    actions = ACTIONS

    def __init__(self, rng, spec):
        self.rng, self.floor = rng, spec.baseline
        width = len(ACTIONS) + 2 * COLS
        self.encoder = NumericalTokens(np.full(width, -np.inf), np.full(width, np.inf))

    def read(self, law):
        masked = law == "observation"
        board, first, other, _ = self.position
        occupied = [-1 if masked and key % 3 == 1 else int(bool(board & (1 << key))) for key in ACTIONS]
        owns = [int(bool(claim & (1 << cell))) for claim in (first, other) for cell in range(COLS)]
        return self.encoder.read(np.asarray((*occupied, *owns)), revision=masked)

    def reset(self, regime, active):
        self.state = game().new_initial_state()
        self.position = (0, 0, 0, 0)
        self.encoder.reset()
        return self.read(regime if active else "stationary")

    def draw_edge(self, action):
        current = self.position[3]
        if self.state.current_player() != current or set(self.state.legal_actions()) != set(legal(self.position[0])):
            raise ValueError("the native board did not match the enumerated legal moves")
        self.state.apply_action(action)
        self.position = step(*self.position, action)
        if self.state.is_terminal():
            if self.position[0] != BOARD or bool(self.state.returns()[0] > 0) != won(*self.position[1:3], "stationary"):
                raise ValueError("the native terminal score did not match the enumerated boxes")

    def step(self, command, regime, active):
        law = regime if active else "stationary"
        action = (command + REMAP) % len(ACTIONS) if law == "actions" else command
        failure = 0. if regime in OUTSIDE else self.floor
        if action not in self.state.legal_actions():
            return self.read(law), failure, True
        self.draw_edge(action)
        while not self.state.is_terminal() and self.position[3] == 1:
            options, weights = zip(*bids(self.position[0], law), strict=True)
            self.draw_edge(self.rng.choices(options, weights)[0])
        done = self.state.is_terminal()
        reward = (1. if won(*self.position[1:3], law) else failure) if done else 0.
        return self.read(law), reward, done

    def close(self):
        pass


class DotsWitness:
    def __init__(self, task, regime):
        self.task, self.regime = task, regime

    def action(self):
        _, action = optimum(*self.task.position, self.regime)
        return (action - REMAP) % len(ACTIONS) if self.regime == "actions" else action
