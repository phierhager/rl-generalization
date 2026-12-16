"""Fit a checkable grammar for irreversible writes and contested completions."""

from dataclasses import dataclass
from functools import cache
from itertools import product
from math import log

import numpy as np

from wide_transfer.spatial_permutation import perfect_matching


MIN_WRITES = 6


def mask(values):
    return sum(int(value != 0) << index for index, value in enumerate(values))


def writable(before, after):
    return tuple(index for index in range(before.shape[1])
                 if np.isin(before[:, index], (0, 1)).all() and np.isin(after[:, index], (0, 1)).all()
                 and (after[:, index] >= before[:, index]).all() and np.any(after[:, index] > before[:, index]))


def atom_fields(before, after, commands, actions, fields):
    moved = np.any(after[:, fields] != before[:, fields], axis=1)
    edges = []
    for action in actions:
        applied = moved & (commands == action)
        edges.append([np.sum(applied & (before[:, field] == 0)) >= MIN_WRITES
                      and np.all(after[applied, field] == 1) for field in fields])
    # Select the fields that could be the compulsory response to at least one command.
    table = np.asarray(edges)
    eligible = table.any(axis=0)
    if eligible.sum() != len(actions):
        return None
    matching = perfect_matching(table[:, eligible])
    if matching is None or not np.all(matching.allowed.sum(axis=1) == 1):
        return None
    candidates = np.asarray(fields)[eligible]
    return tuple(candidates[row.argmax()] for row in matching.allowed)


def ownership(before, after, atoms, other_fields, commands, actions):
    all_states = np.vstack((before, after))
    ends = all_states[:, atoms].all(axis=1)
    partners = {}
    for first in other_fields:
        a = all_states[:, first]
        partners[first] = [second for second in other_fields if second != first and
                           not np.any(a * all_states[:, second]) and np.all((a + all_states[:, second])[ends] == 1)]
    pairs = [(a, b) for a, values in partners.items() if len(values) == 1 for b in values
             if a < b and partners[b] == [a]]
    movements = {action: 1 << index for index, action in enumerate(actions)}
    before_masks = np.asarray([mask(row) for row in before[:, atoms]])
    after_masks = np.asarray([mask(row) for row in after[:, atoms]])
    direct = before_masks | np.asarray([movements[action] for action in commands])
    groups = []
    for first, second in pairs:
        complete = all_states[:, first] + all_states[:, second] > 0
        if not complete.any() or np.sum(complete) == len(complete):
            return None
        requires = np.all(all_states[complete][:, atoms] == 1, axis=0)
        required = mask(requires)
        if not required or not np.array_equal(np.all(all_states[:, atoms][:, requires] == 1, axis=1), complete):
            return None
        winning_move = ((before_masks & required) != required) & ((direct & required) == required)
        winning_move &= before_masks != after_masks
        if winning_move.sum() < MIN_WRITES:
            return None
        if np.all(after[winning_move, first] == 1):
            groups.append((required, first, second))
        elif np.all(after[winning_move, second] == 1):
            groups.append((required, second, first))
        else:
            return None
    return tuple(groups) if 0 < len(groups) <= 8 else None


@dataclass(frozen=True)
class CompletionModel:
    atoms: tuple
    groups: tuple
    action_turn: str
    completion_weight: int
    rewards: tuple = ()

    @property
    def filled(self):
        return (1 << len(self.atoms)) - 1

    def state(self, values):
        bits = mask(values[list(self.atoms)])
        first = mask([values[a] for _, a, _ in self.groups])
        other = mask([values[b] for _, _, b in self.groups])
        return bits, first, other

    def effects(self, state, bit):
        board = state[0] | bit
        prior = state[1] | state[2]
        event = sum(1 << index for index, (required, _, _) in enumerate(self.groups)
                    if board & required == required and not prior & (1 << index))
        return board, event

    @cache
    def background(self, state):
        moves = []
        for index in range(len(self.atoms)):
            bit = 1 << index
            if state[0] & bit:
                continue
            board, event = self.effects(state, bit)
            moves.append(((board, state[1], state[2] | event), event, self.completion_weight if event else 1))
        total = sum(weight for _, _, weight in moves)
        outcomes = {}
        for child, event, weight in moves:
            repeating = child[0] != self.filled and event and self.action_turn == "completion"
            successors = self.background(child) if repeating else ((child, 1.),)
            for after, chance in successors:
                outcomes[after] = outcomes.get(after, 0.) + chance * weight / total
        return tuple(outcomes.items())

    @cache
    def successors(self, state, command):
        bit = 1 << command
        if state[0] & bit:
            return ((state, True, 1.),)
        board, event = self.effects(state, bit)
        next_state = board, state[1] | event, state[2]
        if board == self.filled or self.action_turn == "alone" or self.action_turn == "completion" and event:
            return ((next_state, board == self.filled, 1.),)
        return tuple((after, after[0] == self.filled, chance) for after, chance in self.background(next_state))

    def success(self, first, other):
        difference = first.bit_count() - other.bit_count()
        return all(difference >= margin and (group < 0 or first & (1 << group)) for margin, group in self.rewards)

    @cache
    def best(self, state, remaining):
        if remaining <= 0 or state[0] == self.filled:
            return 0., None
        choices = []
        for command in range(len(self.atoms)):
            if state[0] & (1 << command):
                continue
            value = sum(chance * (self.success(*after[1:]) if done else self.best(after, remaining - 1)[0])
                        for after, done, chance in self.successors(state, command))
            choices.append((value, command))
        return max(choices, default=(0., None))


def compatible_rewards(model, after, gains):
    choices = []
    for margin, group in product(range(-len(model.groups), len(model.groups) + 1), range(-1, len(model.groups))):
        if all(bool(first.bit_count() - other.bit_count() >= margin and (group < 0 or first & (1 << group))) == win
               for (_, first, other), win in zip(after, gains, strict=True)):
            choices.append((margin, group))
    return tuple(choices)


def forecast_loss(model, rows):
    total = 0.
    for before, after, command, done in rows:
        probability = sum(weight for cursor, last, weight in model.successors(before, command)
                          if cursor == after and last == done)
        if probability == 0:
            return None
        total -= log(probability)
    return total / len(rows)


def learn(archive, actions):
    if archive is None or not 2 <= len(actions) <= 20 or len(archive.gain) < 4 * len(actions) * MIN_WRITES:
        return None, {}
    fit = archive.trials % 2 == 0
    first, second = archive.before[fit], archive.after[fit]
    fields = writable(first, second)
    if len(fields) < len(actions) + 2:
        return None, {}
    atoms = atom_fields(first, second, archive.commands[fit], actions, fields)
    if atoms is None:
        return None, {}
    groups = ownership(first, second, atoms, tuple(index for index in fields if index not in atoms),
                       archive.commands[fit], actions)
    if groups is None:
        return None, dict(atoms=len(atoms))
    candidates = [CompletionModel(atoms, groups, "alone", 1),
                  *(CompletionModel(atoms, groups, turn, weight)
                    for turn, weight in product(("alternate", "completion"), (1, 2, 4, 8)))]
    template = candidates[0]
    states = [template.state(row) for row in archive.before]
    outcomes = [template.state(row) for row in archive.after]
    action_indices = np.searchsorted(actions, archive.commands)
    used_fields = (*atoms, *(a for _, a, _ in groups), *(b for _, _, b in groups))
    diagnostics = dict(atoms=len(atoms), groups=len(groups))
    if not np.isin(archive.before[:, used_fields], (0, 1)).all() or not np.isin(archive.after[:, used_fields], (0, 1)).all():
        return None, diagnostics
    training, validation = [], []
    for use_fit, before, after, command, done in zip(fit, states, outcomes, action_indices, archive.terminal, strict=True):
        (training if use_fit else validation).append((before, after, int(command), bool(done)))
    ranking = [(loss, index) for index, model in enumerate(candidates)
               if (loss := forecast_loss(model, training)) is not None]
    if not ranking:
        return None, diagnostics
    selected = candidates[min(ranking)[1]]
    check = forecast_loss(selected, validation)
    if check is None:
        return None, diagnostics
    ended = np.asarray([state[0] == template.filled for state in outcomes]) & archive.terminal
    winning = archive.gain > 0
    if not (np.any(ended & fit & winning) and np.any(ended & fit & ~winning)
            and np.any(ended & ~fit & winning) and np.any(ended & ~fit & ~winning)):
        return None, diagnostics
    rewards = compatible_rewards(selected, [state for state, keep in zip(outcomes, ended & fit, strict=True) if keep],
                                 winning[ended & fit])
    if not rewards:
        return None, diagnostics
    model = CompletionModel(atoms, groups, selected.action_turn, selected.completion_weight, rewards)
    if any(model.success(*state[1:]) != bool(won) for state, won, keep in zip(outcomes, winning, ended & ~fit, strict=True) if keep):
        return None, diagnostics
    return model, dict(diagnostics, response_loss=check, reward_rules=len(rewards), turn=model.action_turn,
                       completion_weight=model.completion_weight)
