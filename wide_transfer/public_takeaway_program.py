"""Identify a small take-away game from public command effects."""

from collections import Counter
from dataclasses import astuple, dataclass
from functools import reduce
from itertools import permutations, product
from operator import xor

import numpy as np

from wide_transfer import evidence_selected_control as discovery


TAG = 'compiled_public_takeaway'
MODULI, THRESHOLD, SCREEN = 96, .97, 6


@dataclass(frozen=True)
class Codec:
    zero: int
    inverse: int
    modulus: int
    piles: int
    maximum: int

    def number(self, words):
        return (words - self.zero) * self.inverse % self.modulus if self.modulus else words - self.zero

    def decode(self, words):
        number = self.number(words)
        combined, quantity = np.divmod(number - 1, self.maximum)
        packed, cursor = np.divmod(combined, self.piles)
        fields = tuple((self.maximum + 1) ** power for power in reversed(range(self.piles)))
        piles = (packed[..., None] // np.asarray(fields)) % (self.maximum + 1)
        return number, packed, cursor, quantity, piles


def rows(histories):
    return np.asarray([(before, command, after) for words, commands in histories
                       for before, command, after in zip(words[:-1], commands, words[1:], strict=True)], dtype=np.int64)


def trial_models(histories, commands):
    finals = [Counter(words[-1] for words, _ in histories[fold::2]) for fold in (0, 1)]
    low, high = (group.most_common(1)[0] for group in finals)
    if low[0] != high[0] or min(low[1] / finals[0].total(), high[1] / finals[1].total()) < .80:
        return None, (), ()
    zero = low[0]
    observed = rows(histories)
    if not observed.size:
        return None, (), ()
    folds = tuple(rows(histories[fold::2]) for fold in (0, 1))
    idle = set(commands)
    for before, applied, after in (fold.T for fold in folds):
        idle = {command for command in idle if same_state(before, applied, after, zero, command)}
    if not idle:
        return None, (), ()
    filtered = observed[(observed[:, 0] != zero) & (observed[:, 2] != zero)]
    steps = set()
    for action in set(filtered[:, 1]):
        subset = filtered[(filtered[:, 1] == action) & (filtered[:, 0] != filtered[:, 2])]
        delta = Counter((subset[:, 2] - subset[:, 0]).tolist())
        steps.update(move for move, _ in delta.most_common(2))
    maximum = int(observed[:, (0, 2)].max())
    mappings = [(1, 0)]
    for modulus in range(maximum + 1, maximum + MODULI + 1):
        for step in sorted(steps):
            if np.gcd(step, modulus) == 1:
                mappings.append((pow(step, -1, modulus), modulus))
    return zero, mappings, folds


def same_state(before, actions, after, terminal, command):
    included = (before != terminal) & (actions == command)
    return np.count_nonzero(included) >= 32 and (before[included] == after[included]).mean() >= THRESHOLD


def score(codec, source, actions):
    before, actual, after = source.T
    living = before != codec.zero
    before, actual, after = before[living], actual[living], after[living]
    _, packed, index, amount, piles = codec.decode(before)
    limit = (codec.maximum + 1) ** codec.piles
    quota = piles[np.arange(len(piles)), index]
    if (np.any((packed <= 0) | (packed >= limit)) or np.any(amount >= np.maximum(1, quota))):
        return {}
    number, next_board, next_index, next_amount, next_piles = codec.decode(after)
    same = before == after
    remaining = piles.copy()
    remaining[np.arange(len(piles)), index] -= amount + 1
    difference = remaining - next_piles
    returns = (difference >= 0).all(axis=1) & ((difference > 0).sum(axis=1) == 1) & (next_board > 0)
    terminal = number == 0
    terminal_possible = (remaining > 0).sum(axis=1) <= 1
    eligible = amount < quota
    assertions = (same, (packed == next_board) & (next_index == (index + 1) % codec.piles) & (next_amount == 0),
                  (packed == next_board) & (next_index == index) & (next_amount == (amount + 1) % np.maximum(1, quota)),
                  (~eligible & same) | (eligible & ((terminal & terminal_possible)
                                                    | (~terminal & returns & (next_index == index) & (next_amount == 0)))))
    return {action: tuple(float(matches[actual == action].mean()) for matches in assertions)
            for action in actions if np.count_nonzero(actual == action) >= 32}


def identify(histories, commands):
    if len(histories) < 16 or len(commands) != 4:
        return None
    zero, mappings, folds = trial_models(histories, commands)
    if not folds:
        return None
    for (inverse, modulus), piles, maximum in product(mappings, range(2, 5), range(3, 8)):
        codec = Codec(zero, inverse, modulus, piles, maximum)
        training = score(codec, folds[0], commands)
        if len(training) != len(commands):
            continue
        bindings = [assignment for assignment in permutations(commands)
                    if all(training[action][index] >= THRESHOLD for index, action in enumerate(assignment))]
        if len(bindings) != 1:
            continue
        checked = score(codec, folds[1], commands)
        if set(checked) == set(commands) and all(checked[action][index] >= THRESHOLD
                                                 for index, action in enumerate(bindings[0])):
            return codec, bindings[0]
    return None


def losing(piles, reverse):
    if reverse and max(piles) <= 1:
        return sum(piles) % 2 == 1
    return reduce(xor, piles, 0) == 0


class Controller:
    guards, table = {}, {}

    def __init__(self, reference, specification, evidence):
        codec, self.commands, self.reverse = specification
        self.codec, self.reference, self.representation = Codec(*codec), reference, self
        self.fallback, self.evidence = reference.fallback, evidence
        self.offers = dict(enumerate(self.commands[1:]))

    def start(self, observation):
        return observation[0] if self.evidence else observation

    def advance(self, _state, _action, observation):
        return self.start(observation)

    def action(self, context, _remaining, abort=False):
        if abort:
            return self.fallback
        idle, choose, increment, commit = self.commands
        number, packed, cursor, quantity, board = self.codec.decode(np.asarray(context))
        if number < 1 or not 0 < packed < (self.codec.maximum + 1) ** self.codec.piles:
            return idle
        cursor, quantity = int(cursor), int(quantity)
        heaps = tuple(board.tolist())
        if quantity >= max(1, heaps[cursor]):
            return idle
        options = []
        for index, pile in enumerate(heaps):
            rotations = (index - cursor) % self.codec.piles
            current = 0 if rotations else quantity
            for amount in range(1, pile + 1):
                remainder = (*heaps[:index], pile - amount, *heaps[index + 1:])
                options.append((not losing(remainder, self.reverse), rotations + (amount - 1 - current) % pile, index, amount))
        _, _, index, amount = min(options)
        return choose if index != cursor else (increment if amount != quantity + 1 else commit)


def restore(reference, _horizon, rules, *, evidence=False):
    return discovery.base.DeadlineController(Controller(reference, rules[0][0][2], evidence))


def choose(trials, reference, fitted, conventions=(False, True)):
    if fitted is None:
        return ()
    codec, actions = fitted
    for reverse in conventions:
        rules = (((TAG, 'takeaway', (astuple(codec), actions, reverse)), ()),)
        candidate = restore(reference, trials.span - 1, rules, evidence=True)
        for _ in range(SCREEN):
            outcome = trials.sample(candidate, 'takeaway_terminal_check')
            if outcome is None or outcome[1] < trials.floor + .80 * (1. - trials.floor):
                break
        else:
            return rules
    return ()
