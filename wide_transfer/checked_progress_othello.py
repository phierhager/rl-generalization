"""Native Othello with stochastic opponent strengths and public legal-move ranks."""

from itertools import product

import numpy as np

from wide_transfer.evidence_frontier_tasks import PublicTask, translate


HORIZON = 34
CHOICES, PASS = 16, 64
MASK = np.arange(2, 64, 3)
NEIGHBORS = tuple((r, c) for r, c in product((-1, 0, 1), repeat=2) if r or c)
CORNERS = (0, 7, 56, 63)
NEAR_CORNERS = ((1, 8, 9), (6, 14, 15), (48, 49, 57), (54, 55, 62))
PERIMETER = np.array([i for i in range(64) if i // 8 in (0, 7) or i % 8 in (0, 7)])


def board(state, player=0):
    observation = np.asarray(state.observation_tensor(player), dtype=np.int8).reshape(3, 64)
    return observation[1] - observation[2]


def line(r, c, dr, dc):
    result = []
    r, c = r + dr, c + dc
    while 0 <= r < 8 and 0 <= c < 8:
        result.append(8 * r + c)
        r, c = r + dr, c + dc
    return tuple(result)


LINES = tuple(tuple(line(r, c, dr, dc) for dr, dc in NEIGHBORS) for r, c in product(range(8), repeat=2))


def flips(grid, move, player):
    for path in LINES[move]:
        stop = 0
        while stop < len(path) and grid[path[stop]] == -player:
            stop += 1
        if stop and stop < len(path) and grid[path[stop]] == player:
            yield from path[:stop]


def mobility(grid, player):
    return sum(any(True for _ in flips(grid, int(move), player)) for move in np.flatnonzero(grid == 0))


def corner_risk(grid, command):
    return sum(grid[corner] <= 0 and command in adjacent for corner, adjacent in zip(CORNERS, NEAR_CORNERS, strict=True))


def opponent_rank(grid, command):
    if command == PASS:
        return 0
    return 14 * (command in CORNERS) - 8 * corner_risk(grid, command) + sum(1 for _ in flips(grid, int(command), 1))


def rank_move(grid, command, objective):
    if command == PASS:
        return 0.
    updated = grid.copy()
    changed = list(flips(grid, int(command), 1))
    updated[command] = 1
    updated[changed] = 1
    risk = corner_risk(grid, command)
    endgame = np.count_nonzero(grid == 0) < 13
    own = updated[PERIMETER] if objective else updated
    return (14. * (command in CORNERS) - 8. * risk + (2. if endgame else .08) * np.sum(np.maximum(-1, own))
            + (1.2 if objective else .35) * (command in PERIMETER) - .65 * mobility(updated, -1))


class Othello(PublicTask):
    actions = tuple(range(CHOICES))

    def __init__(self, rng, spec):
        import pyspiel

        super().__init__(rng, spec, (-2,) * 64 + (-1,) * CHOICES + (0,), (1,) * 64 + (64,) * CHOICES + (spec.horizon,))
        self.game = pyspiel.load_game("othello")

    def view(self, law):
        cells = board(self.state)
        if law == "observation":
            cells[MASK] = -2
        available = tuple(self.state.legal_actions())[:CHOICES] if not self.state.is_terminal() else ()
        return (*cells, *available, *((-1,) * (CHOICES - len(available))), self.elapsed)

    def reset(self, regime, active):
        self.encoder.reset()
        self.state = self.game.new_initial_state()
        for _ in range(4):
            self.state.apply_action(self.rng.choice(self.state.legal_actions()))
        self.elapsed, self.strong = 0, self.rng.random() < .5
        return self.read(regime if active else "stationary")

    def step(self, command, regime, active):
        law = regime if active else "stationary"
        rank = translate(command, law, CHOICES, 5)
        choices = self.state.legal_actions()[:CHOICES]
        self.elapsed += 1
        if rank >= len(choices):
            return self.read(law), self.floor, True
        self.state.apply_action(choices[rank])
        while not self.state.is_terminal() and self.state.current_player() == 1:
            choices = self.state.legal_actions()
            if self.rng.random() < (.14 if law == "dynamics" else .09):
                self.strong = not self.strong
            if self.rng.random() < ((.84 if self.strong else .31) if law == "dynamics" else (.54 if self.strong else .11)):
                cells = board(self.state, 1)
                option = max(choices, key=lambda move: opponent_rank(cells, move))
            else:
                option = self.rng.choice(choices)
            self.state.apply_action(option)
        done = self.state.is_terminal() or self.elapsed >= self.horizon - 1
        cells = board(self.state)
        won = (cells[PERIMETER].sum() if law == "objective" else cells.sum()) > 0
        payout = (1. if won else self.floor) if done else 0.
        return self.read(law), payout, done


class OthelloWitness:
    def __init__(self, task, law):
        self.task, self.law = task, law

    def action(self):
        grid = np.asarray(self.task.public[:64])
        options = [i for i, position in enumerate(self.task.public[64:64 + CHOICES]) if position >= 0]
        chosen = max(options, key=lambda i: rank_move(grid, self.task.public[64 + i], self.law == "objective"))
        return translate(chosen, self.law, CHOICES, -5)
