"""Use native cooperative Hanabi with private cards and shared hint tokens."""

import re
from collections import Counter
from dataclasses import dataclass
from functools import cache

from wide_transfer.envelope_panel import OUTSIDE
from wide_transfer.typed_portfolio import NumericalTokens


HORIZON = 24
COLORS, RANKS, HAND = "RYG", (1, 2, 3), 2
POINTS, TOKENS = 5, 3
CARDS = tuple((color, rank) for color in COLORS for rank in RANKS)
HEADER = re.compile(r"Life tokens: (\d+)\nInfo tokens: (\d+)\nFireworks: R(\d+) Y(\d+) G(\d+)")
CARD = re.compile(r"([RYG])([123])")


@cache
def game():
    import pyspiel

    native = pyspiel.load_game("hanabi", {"players": 2, "colors": len(COLORS), "ranks": len(RANKS), "hand_size": HAND,
                                          "max_information_tokens": TOKENS, "max_life_tokens": 2})
    if native.num_distinct_actions() != 10:
        raise ValueError("the native Hanabi command catalogue changed")
    return native


@dataclass(frozen=True)
class View:
    lives: int
    tokens: int
    levels: tuple
    own: tuple
    visible: tuple
    other: tuple
    deck: int
    discarded: tuple


def knowledge(line):
    possible = line.split("|", 3)[-1].strip()
    return tuple(color for color in COLORS if color in possible), tuple(rank for rank in RANKS if str(rank) in possible)


def observation(board, player):
    public = board.observation_string(player)
    header = HEADER.search(public)
    if header is None:
        raise ValueError("unexpected native Hanabi status")
    lives, tokens, *levels = map(int, header.groups())
    hands, tail = public.split("Hands:\n", 1)[1].split("Deck size: ", 1)
    own, other = ([line for line in group.splitlines() if " || " in line] for group in hands.split("-----", 1))
    visible = tuple((line[0], int(line[1])) for line in other)
    deck, discarded = tail.split("\nDiscards:", 1)
    return View(lives, tokens, tuple(levels), tuple(map(knowledge, own)), visible, tuple(map(knowledge, other)),
                int(deck), tuple((color, int(rank)) for color, rank in CARD.findall(discarded)))


def wire(action, law):
    return (action + 3) % 10 if law == "actions" else action


def card_options(reading, counts):
    colors, ranks = reading
    return [(color, rank, counts[color, rank]) for color in colors for rank in ranks if counts[color, rank] > 0]


def chances(view, masked):
    remaining = Counter({(color, rank): 4 - rank for color, rank in CARDS})
    remaining.subtract(view.discarded)
    remaining.subtract(view.visible)
    for color, level in zip(COLORS, view.levels, strict=True):
        remaining.subtract((color, rank) for rank in RANKS if rank <= level)
    result = []
    for colors, ranks in view.own:
        possible = card_options((colors, RANKS if masked else ranks), remaining)
        total = max(1, sum(weight for _, _, weight in possible))
        playable = sum(weight for color, rank, weight in possible if view.levels[COLORS.index(color)] + 1 == rank)
        obsolete = sum(weight for color, rank, weight in possible if view.levels[COLORS.index(color)] >= rank)
        result.append((playable / total, obsolete / total))
    return result


def hint_gain(view, action):
    coordinate, label = (0, COLORS[action - 4]) if action < 7 else (1, RANKS[action - 7])
    score = 0.
    for actual, prior in zip(view.visible, view.other, strict=True):
        level = view.levels[COLORS.index(actual[0])]
        alternatives = [tuple(values) if i != coordinate else tuple(value for value in values
                        if (value == label) == (actual[coordinate] == label)) for i, values in enumerate(prior)]
        if any(not part for part in alternatives):
            raise ValueError("a legal native hint contradicted its observation")
        reduction = len(prior[coordinate]) - len(alternatives[coordinate])
        if actual[1] == level + 1 and reduction:
            before, after = len(prior[0]) * len(prior[1]), len(alternatives[0]) * len(alternatives[1])
            score = max(score, 2 * (1 / after - 1 / before) + .1 * reduction)
    return score


def cooperate(view, legal, masked=False):
    options = chances(view, masked)

    def value(action):
        if action < 2:
            obsolete = options[action][1]
            return .34 + .55 * obsolete + .08 * (view.tokens == 0), -action
        if action < 4:
            probability = options[action - 2][0]
            penalty = 2 if view.lives > 1 else 5
            return 3 * probability - penalty * (1 - probability), -action
        return .23 + hint_gain(view, action), -action

    return max(legal, key=value)


class Hanabi:
    actions = tuple(range(10))

    def __init__(self, rng, spec):
        self.rng, self.floor = rng, spec.baseline
        self.encoder = NumericalTokens([0] * 30, [2, 3, 18, 3, 3, 3, *([7] * 8), *([3] * 16)])

    def observe(self, law):
        view = observation(self.board, 0)
        counts = Counter(view.discarded)
        fields = [view.lives, view.tokens, view.deck, *view.levels]
        for side, readings in enumerate((view.own, view.other)):
            for index in range(HAND):
                colors, ranks = readings[index] if index < len(readings) else ((), ())
                fields.extend((sum(1 << COLORS.index(color) for color in colors),
                               0 if law == "observation" and side == 0 else sum(1 << (rank - 1) for rank in ranks)))
        for index in range(HAND):
            if index < len(view.visible):
                color, rank = view.visible[index]
                fields.extend((COLORS.index(color) + 1, rank))
            else:
                fields.extend((0, 0))
        fields.extend(counts[card] for card in CARDS)
        fields.extend(len(readings) for readings in (view.own, view.other, view.visible))
        self.public = view
        return self.encoder.read(fields, revision=law == "observation")

    def advance(self, law):
        while not self.board.is_terminal() and self.board.current_player() != 0:
            if self.board.is_chance_node():
                labels, weights = zip(*self.board.chance_outcomes(), strict=True)
                action = self.rng.choices(labels, weights)[0]
            else:
                legal = self.board.legal_actions()
                choices = [action for action in legal if action < 2]
                repeat = law == "dynamics" and choices and self.rng.random() < .23
                action = choices[0] if repeat else cooperate(observation(self.board, 1), legal)
            self.board.apply_action(action)

    def reset(self, regime, active):
        law = regime if active else "stationary"
        self.board = game().new_initial_state()
        self.encoder.reset()
        self.advance(law)
        return self.observe(law)

    def step(self, command, regime, active):
        law = regime if active else "stationary"
        retreat = 0. if regime in OUTSIDE else self.floor
        action = wire(command, law)
        if action not in self.board.legal_actions():
            return self.observe(law), retreat, True
        self.board.apply_action(action)
        self.advance(law)
        public = self.observe(law)
        if not self.board.is_terminal():
            return public, 0., False
        winning = max(self.public.levels) == len(RANKS) if law == "objective" else sum(self.public.levels) >= POINTS
        return public, 1. if self.public.lives and winning else retreat, True

    def close(self):
        pass


class HanabiWitness:
    def __init__(self, task, law):
        self.task, self.law = task, law

    def action(self):
        legal = self.task.board.legal_actions()
        action = cooperate(self.task.public, legal, self.law == "observation")
        return (action - 3) % 10 if self.law == "actions" else action
