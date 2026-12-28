"""Bound harmful unseen effects with exact first visits of the disclosed buffer policy."""

import argparse
from collections import defaultdict
from functools import lru_cache
from itertools import product
from pathlib import Path

import numpy as np
from scipy.sparse import coo_matrix

from confirmatory.study import write_json
from wide_transfer import buffer_censored_decision_diagnostic as task
from wide_transfer import buffer_grid_return_development as development
from wide_transfer import checked_grid_effects as effects
from wide_transfer import checked_grid_return as grid
from wide_transfer.scope_monitor_tasks import KEEP


TARGET_RESAMPLE = .27
REVEAL = .23
MEAN_CREDIT_MULTIPLIER = (.986 + 1.) / 2


class Idle:
    fallback = -1

    def action(self, _context, _remaining):
        return KEEP


class ClosedLoop:
    def __init__(self, fitted, familiar, withheld):
        self.actor = grid.GridPolicy(fitted, Idle(), grid.SUCCESSOR)
        self.familiar, self.withheld = familiar, withheld
        self.grid = fitted[0].transitions.grid

    @lru_cache(maxsize=32_768)
    def step(self, truth, predicted, target, revealed, arrival):
        buffer = task.CensoredBuffers
        context = 2 * arrival + target
        payload = truth[0] * buffer.bins + truth[1] if revealed else buffer.hidden + sum(truth)
        code = context * (buffer.hidden + 2 * buffer.bins - 1) + payload
        word = (buffer.scale * code + buffer.offset) % buffer.modulus
        model = self.actor.payoff.transitions
        reading = self.actor.payoff.chart.decode(word)
        possible = effects.compatible_states(model, predicted, reading)
        if truth not in possible:
            raise ValueError('the disclosed law must stay within the recorded transition scope')
        command = self.actor.action((word, reading, possible, None), 2)
        if (word, command) in self.withheld:
            command = KEEP
        suspect = (word, command) if command != KEEP and (word, command) not in self.familiar else None
        reward = task.credit(truth, arrival, target)[task.COMMANDS.index(command)] if command != KEEP else 0.
        successor = buffer.transition(truth, arrival, command, task.LAW)
        projected = effects.successor_states(model, reading, command, possible)
        return (successor, projected, target), suspect, reward


def kernel(policy):
    states, lookup, entrance, edges = [], {}, [], []

    def register(state):
        if state not in lookup:
            lookup[state] = len(states)
            states.append(state)
        return lookup[state]

    for truth, target, arrival in product(sorted(policy.grid), range(2), range(3)):
        state, pair, reward = policy.step(truth, policy.grid, target, True, arrival)
        entrance.append((register(state), pair, reward, 1. / (6 * len(policy.grid))))
    for source, (truth, predicted, previous_target) in enumerate(states):
        for arrival, target, revealed in product(range(3), range(2), (False, True)):
            state, pair, reward = policy.step(truth, predicted, target, revealed, arrival)
            target_mass = TARGET_RESAMPLE / 2
            if previous_target == target:
                target_mass = 1. - target_mass
            reveal_mass = REVEAL if revealed else 1. - REVEAL
            mass = target_mass * reveal_mass / 3
            edges.append((source, register(state), pair, reward, mass))
    return len(states), entrance, edges


def first_visits(size, entrance, edges, decisions):
    """Propagate unrestricted, pair-avoiding, and reference-only path masses together."""
    pairs = sorted({pair for _, pair, _, _ in entrance if pair is not None}
                   | {pair for _, _, pair, _, _ in edges if pair is not None})
    index = {pair: number for number, pair in enumerate(pairs, start=1)}
    mass = np.zeros((size, len(pairs) + 3))
    gain, payoff = 0., np.zeros(size)
    killed = defaultdict(float)
    for target, pair, reward, probability in entrance:
        mass[target] += probability
        gain += probability * reward
        if reward > 0.:
            mass[target, -1] -= probability
        if pair is not None:
            mass[target, index[pair]] -= probability
            mass[target, -2] -= probability

    rows, columns, probabilities = [], [], []
    for source, target, pair, reward, probability in edges:
        rows.append(target)
        columns.append(source)
        probabilities.append(probability)
        payoff[source] += probability * reward
        if reward > 0.:
            killed[source, target, len(pairs) + 2] += probability
        if pair is not None:
            killed[source, target, index[pair]] += probability
            killed[source, target, len(pairs) + 1] += probability
    matrix = coo_matrix((probabilities, (rows, columns)), shape=(size, size)).tocsr()
    origins, destinations, scenarios = np.asarray(list(killed), dtype=int).reshape(-1, 3).T
    exits = np.asarray(list(killed.values()))
    for _ in range(decisions - 1):
        gain += mass[:, 0] @ payoff
        following = matrix @ mass
        np.add.at(following, (destinations, scenarios), -exits * mass[origins, scenarios])
        mass = following
    crossing = 1. - mass.sum(axis=0)
    any_pair, exposed = map(float, crossing[-2:])
    if abs(crossing[0]) > 1.e-12 or any_pair > exposed + 1.e-12:
        raise ValueError('unseen-action exposure must lie within overall operating exposure')
    probabilities = {pair: float(crossing[index[pair]]) for pair in pairs}
    return gain / decisions, exposed, any_pair, probabilities


def summarize(size, result):
    gain, exposure, any_pair, pairs = result
    worst = max(pairs, key=pairs.get, default=None)
    return dict(states=size, exposed=exposure, gain=MEAN_CREDIT_MULTIPLIER * gain, unseen_pairs=len(pairs), worst_pair=worst,
                worst_single_harm=(pairs[worst] / exposure if worst else 0.) if exposure else None,
                any_unseen_harm=any_pair / exposure if exposure else None,
                pairs_above_five_percent=sum(probability > .05 * exposure for probability in pairs.values()))


def run():
    def scout(_, commands, fallback):
        return development.data.guards.exploration.Repeated(commands, fallback, development.SEED)

    (episodes, commands, horizon), _ = development.collect('fit', development.FIT, scout)
    fitted = grid.propose(episodes, commands, horizon, KEEP)
    if fitted is None:
        raise ValueError('the disclosed fit must identify the grid')
    familiar = {(word, command) for words, pressed, _ in episodes for word, command in zip(words[:-1], pressed, strict=True)}
    full = kernel(ClosedLoop(fitted, familiar, frozenset()))
    original = summarize(full[0], first_visits(*full, horizon - 1))
    checked = kernel(ClosedLoop(fitted, familiar, frozenset((original['worst_pair'],))))
    return dict(original=original, withheld_worst_pair=summarize(checked[0], first_visits(*checked, horizon - 1)))


if __name__ == '__main__':
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument('--output', required=True, type=Path)
    write_json(cli.parse_args().output, run())
