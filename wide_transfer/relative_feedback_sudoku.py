"""Expose native Sudoku assignments through a fixed scan of editable cells."""

from functools import cache
from random import Random

import numpy as np

from wide_transfer.typed_portfolio import NumericalTokens


SIZE, HORIZON = 9, 54
REMAP = 2


@cache
def simulator():
    import jax
    import jumanji

    puzzle = jumanji.make("Sudoku-very-easy-v0")
    return jax.jit(puzzle.reset), jax.jit(puzzle.step)


class Sudoku:
    actions = tuple(range(SIZE))

    def __init__(self, rng, spec):
        self.rng, self.floor = rng, spec.baseline
        size = SIZE**2 + SIZE
        self.encoder = NumericalTokens(np.full(size, -np.inf), np.full(size, np.inf))
        self.reset_native, self.step_native = simulator()

    def read(self, regime, active):
        masked = regime == "observation" and active
        board = np.asarray(self.state.board)
        self.public_board = board
        empty = np.flatnonzero(board.ravel() < 0)
        self.cell = divmod(int(empty[0]), SIZE) if empty.size else None
        available = np.asarray(self.state.action_mask[self.cell], dtype=float) if self.cell is not None else np.zeros(SIZE)
        if masked:
            available[::2] = -1
        return self.encoder.read(np.r_[available, board.ravel()], revision=masked)

    def reset(self, regime, active):
        import jax

        self.state, _ = self.reset_native(jax.random.PRNGKey(self.rng.getrandbits(32)))
        self.play = Random(self.rng.getrandbits(64))
        board = np.asarray(self.state.board)
        self.target = next((slice(i, i + 3), slice(j, j + 3)) for i in range(0, SIZE, 3)
                           for j in range(0, SIZE, 3) if (board[i:i + 3, j:j + 3] < 0).any())
        self.encoder.reset()
        return self.read(regime, active)

    def step(self, command, regime, active):
        mode = regime if active else "stationary"
        if mode == "dynamics" and self.play.random() < .10:
            return self.read(regime, active), 0.0, False
        digit = (command + REMAP) % SIZE if mode == "actions" else command
        valid = bool(self.state.action_mask[(*self.cell, digit)])
        self.state, result = self.step_native(self.state, np.asarray((*self.cell, digit), dtype=np.int32))
        won = valid and (float(result.reward) > 0 or (mode == "objective" and bool((self.state.board[self.target] >= 0).all())))
        done = bool(result.last()) or won
        return self.read(regime, active), 1.0 if won else self.floor if done else 0.0, done

    def close(self):
        pass


def solve(board):
    answer = np.array(board, copy=True)

    def options(i, j):
        box = answer[i // 3 * 3:i // 3 * 3 + 3, j // 3 * 3:j // 3 * 3 + 3]
        excluded = set(answer[i, :]) | set(answer[:, j]) | set(box.ravel())
        return tuple(value for value in range(SIZE) if value not in excluded)

    def fill():
        cells = np.argwhere(answer < 0)
        if not cells.size:
            return True
        available = ((options(row, col), row, col) for row, col in cells)
        choices, i, j = min(available, key=lambda item: len(item[0]))
        for digit in choices:
            answer[i, j] = digit
            if fill():
                return True
        answer[i, j] = -1
        return False

    if not fill():
        raise ValueError("the registered Sudoku puzzle had no completion")
    return answer


class PuzzleWitness:
    def __init__(self, task, regime):
        self.task, self.regime = task, regime
        self.solution = solve(task.public_board)

    def action(self):
        digit = int(self.solution[self.task.cell])
        return (digit - REMAP) % SIZE if self.regime == "actions" else digit
