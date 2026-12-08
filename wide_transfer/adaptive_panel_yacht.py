"""Use native OpenSpiel Yacht to test stochastic allocation to irrevocable score slots."""

from collections import Counter
from functools import cache, lru_cache
from itertools import combinations_with_replacement
from math import factorial, prod
import re

import numpy as np

from wide_transfer.envelope_panel import OUTSIDE
from wide_transfer.typed_portfolio import NumericalTokens


HORIZON = 37
DICE, SIDES = 5, 6
FACES = tuple(range(1, SIDES + 1))
SCORE_START, CATEGORIES = 32, 12
SCORES = re.compile(r"^  (.+): (\d+)$", re.MULTILINE)
CURRENT = re.compile(r"Dice: ((?:\d+ ?){5})\nRoll: (\d)/3")
POINTS, COMBINATIONS = 105, 42
PRIORITY = (3, 6, 9, 12, 15, 18, 18, 12, 14, 18, 15, 10)


@cache
def game():
    import pyspiel

    return pyspiel.load_game("yacht", {"players": 1, "dice_sides": SIDES, "sort_dice": False})


@cache
def categories():
    board = game().new_initial_state()
    board.apply_action(0)
    board.apply_action(0)
    names = tuple(SCORES.findall(str(board.child(action)))[0][0] for action in board.legal_actions())
    if len(names) != CATEGORIES or len(set(names)) != CATEGORIES:
        raise ValueError("the native Yacht scoring catalogue changed")
    return names


def read_board(board):
    description = str(board)
    found = CURRENT.search(description)
    if found is None:
        raise ValueError("unexpected native Yacht observation format")
    dice = tuple(map(int, found[1].split()))
    score = {name: int(value) for name, value in SCORES.findall(description)}
    return dice, int(found[2]), tuple(score.get(name, -1) for name in categories())


def assignment(action, law):
    return (action + 13) % (SCORE_START + CATEGORIES) if law == "actions" else action


def chance_code(faces):
    return sum((face - 1) * SIDES**position for position, face in enumerate(faces))


def dice_weights(law):
    return (3, 1, 1, 1, 1, 1) if law == "dynamics" else (1,) * SIDES


class Yacht:
    actions = tuple(range(SCORE_START + CATEGORIES))

    def __init__(self, rng, spec):
        self.rng, self.floor = rng, spec.baseline
        size = DICE + CATEGORIES + 1
        self.encoder = NumericalTokens(np.full(size, -np.inf), np.full(size, np.inf))

    def observe(self, law):
        dice, roll, scores = read_board(self.board)
        if law == "observation":
            dice = (*dice[:-1], -1)
        self.public = dice, roll, scores
        return self.encoder.read((*dice, *scores, roll), revision=law == "observation")

    def roll(self, law, count):
        if self.board.is_chance_node():
            code = chance_code(self.rng.choices(FACES, dice_weights(law), k=count))
            self.board.apply_action(code)

    def reset(self, regime, active):
        law = regime if active else "stationary"
        self.board = game().new_initial_state()
        self.encoder.reset()
        self.roll(law, DICE)
        return self.observe(law)

    def step(self, command, regime, active):
        law = regime if active else "stationary"
        action = assignment(command, law)
        retreat = 0. if regime in OUTSIDE else self.floor
        if action not in self.board.legal_actions():
            return self.observe(law), retreat, True
        self.board.apply_action(action)
        self.roll(law, DICE if action >= SCORE_START else action.bit_count())
        done = self.board.is_terminal()
        if not done:
            return self.observe(law), 0., False
        _, _, scores = read_board(self.board)
        success = sum(scores[6:]) >= COMBINATIONS if law == "objective" else sum(scores) >= POINTS
        return self.observe(law), 1. if success else retreat, True

    def close(self):
        pass


@cache
def score_table(dice):
    board = game().new_initial_state()
    board.apply_action(chance_code(dice))
    if tuple(read_board(board)[0]) != dice:
        raise ValueError("the native chance outcome encoding changed")
    board.apply_action(0)
    return tuple(read_board(board.child(a))[2][a - SCORE_START] for a in range(SCORE_START, SCORE_START + CATEGORIES))


@cache
def distribution(kept, weighted):
    weights = dice_weights("dynamics" if weighted else "stationary")
    probabilities = {face: weight / sum(weights) for face, weight in zip(FACES, weights, strict=True)}
    remainder = DICE - len(kept)
    return tuple((score_table(tuple(sorted((*kept, *added)))), factorial(remainder) * prod(probabilities[v]**n / factorial(n)
                  for v, n in Counter(added).items())) for added in combinations_with_replacement(FACES, remainder))


@lru_cache(maxsize=100000)
def expected(kept, available, regime):
    return sum(probability * max((scores[i] - PRIORITY[i]) if regime != "objective" or i >= 6 else 0
                                 for i in available)
               for scores, probability in distribution(kept, regime == "dynamics"))


@cache
def visible_expectation(dice):
    kept = tuple(sorted(dice))
    if len(kept) == DICE:
        return score_table(kept)
    possibilities = distribution(kept, False)
    return tuple(sum(probability * scores[i] for scores, probability in possibilities) for i in range(CATEGORIES))


@cache
def public_rolls(kept, width):
    unknown = width - len(kept)
    return tuple((tuple(sorted((*kept, *added))), factorial(unknown) / (SIDES**unknown * prod(factorial(n)
                  for n in Counter(added).values()))) for added in combinations_with_replacement(FACES, unknown))


@lru_cache(maxsize=50000)
def masked_expected(kept, width, available):
    return sum(probability * max(immediate[i] - PRIORITY[i] for i in available)
               for values, probability in public_rolls(kept, width) for immediate in (visible_expectation(values),))


class YachtWitness:
    def __init__(self, task, regime):
        self.task, self.regime = task, regime

    def action(self):
        regime = self.regime
        dice, roll, scores = self.task.public
        visible = tuple(value for value in dice if value > 0)
        available = tuple(index for index, value in enumerate(scores) if value < 0)
        if roll == 3:
            immediate = visible_expectation(visible)
            index = max(available, key=lambda i: ((immediate[i] - PRIORITY[i]) * int(regime != "objective" or i >= 6),
                                                  immediate[i] * int(regime != "objective" or i >= 6), -i))
            action = SCORE_START + index
        else:
            def after_reroll(mask):
                kept = tuple(sorted(value for i, value in enumerate(visible) if not mask & (1 << i)))
                return masked_expected(kept, len(visible), available) if regime == "observation" else expected(kept, available, regime)

            action = max(range(1 << len(visible)), key=after_reroll)
        return (action - 13) % (SCORE_START + CATEGORIES) if regime == "actions" else action
