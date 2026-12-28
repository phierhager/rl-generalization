"""Fit a terminal payoff score in checked successor directions on a learned grid."""

from collections import Counter
from functools import lru_cache

import numpy as np

from wide_transfer import checked_grid_effects as effects
from wide_transfer import checked_grid_readout as readout
from wide_transfer import history_return_contrast_development as model


RAW, SUCCESSOR, PAIRED, REFERENCE_MODEL, FULL = GUARDS = (
    'raw_reading', 'successor', 'paired_successor', 'checked_reference', 'unrestricted')
WIDTH = 6


@lru_cache(maxsize=512)
def basis(size, state):
    x, y = (value / (size - 1) for value in state)
    return np.asarray((1., x, y, x * x, y * y, x * y))


def traces(episodes, chart):
    return [(tuple(map(chart.decode, words)), commands, payoff) for words, commands, payoff in episodes]


class Payoff:
    def __init__(self, chart, transitions, commands, anchor):
        self.chart, self.transitions, self.commands, self.anchor = chart, transitions, commands, anchor
        self.indices = {command: index for index, command in enumerate(commands)}
        self.width = WIDTH * chart.contexts + len(commands)
        self.weights = np.zeros(self.width)

    @lru_cache(maxsize=16_384)
    def features(self, context, command, successors):
        vector = np.zeros(self.width)
        if command != self.anchor:
            first = WIDTH * context
            vector[first:first + WIDTH] = np.mean([basis(self.chart.size, state) for state in sorted(successors)], axis=0)
            vector[WIDTH * self.chart.contexts + self.indices[command]] = 1.
        return vector

    def fit(self, episodes, horizon):
        design, returns = [], []
        for readings, actions, value in episodes:
            row = np.zeros(self.width)
            for note, action in zip(effects.replay(readings, actions, self.transitions), actions):
                if note.contradicted:
                    raise ValueError('all fitted payoff histories must remain compatible with the checked grid')
                successors = effects.successor_states(self.transitions, note.reading, action, note.states)
                row += self.features(note.reading.context, action, successors)
            design.append(row / horizon)
            returns.append(value)
        x, y = np.asarray(design), np.asarray(returns)
        x -= x.mean(axis=0)
        y -= y.mean()
        gram = x @ x.T + model.PENALTY * np.eye(len(x))
        self.weights = x.T @ np.linalg.solve(gram, y)

    def lower_score(self, context, action, successors):
        if action == self.anchor:
            return 0.
        start = WIDTH * context
        weights = self.weights[start:start + WIDTH]
        control = self.weights[WIDTH * self.chart.contexts + self.indices[action]]
        return control + min(float(basis(self.chart.size, result) @ weights) for result in successors)

    def recurring(self, episodes):
        resets = Counter()
        for readings, actions, _ in episodes:
            evidence = set()
            for note, action in zip(effects.replay(readings, actions, self.transitions), actions):
                if note.contradicted:
                    break
                successors = effects.successor_states(self.transitions, note.reading, action, note.states)
                if len(successors) == 1:
                    evidence.add((note.reading.context, next(iter(successors)), action == self.anchor))
            resets.update(evidence)
        return frozenset(pair for pair, count in resets.items() if count >= 2)


def propose(episodes, commands, horizon, anchor):
    fitted = readout.identify([(words, actions) for words, actions, _ in episodes])
    if fitted is None:
        return None
    chart, transitions, _ = fitted
    decoded = traces(episodes, chart)
    split = len(decoded) // 2
    halves = decoded[:split], decoded[split:]
    payoff = Payoff(chart, transitions, commands, anchor)
    payoff.fit(decoded, horizon)
    scope = payoff.recurring(halves[0]) & payoff.recurring(halves[1])
    checks = tuple(effects.BoundedEffects(chart.size, effects.revealed_edges([(words, actions) for words, actions, _ in half]))
                   for half in halves)
    return payoff, scope, checks


class GridPolicy:
    table, guards = {}, {}

    def __init__(self, fitted, reference, guard, vocabulary=()):
        if guard not in GUARDS:
            raise ValueError('select a grid support rule')
        self.payoff, self.scope, self.checks = fitted
        self.reference, self.guard, self.vocabulary = reference, guard, frozenset(vocabulary)
        self.representation, self.fallback = self, reference.fallback

    def start(self, observation):
        word = model.unwrap(observation)
        reading = self.payoff.chart.decode(word)
        transitions = self.payoff.transitions
        states = effects.compatible_states(transitions, transitions.grid, reading) if reading is not None else frozenset()
        return word, reading, states, self.reference.representation.start(observation)

    def advance(self, context, command, observation):
        _, previous, states, reference = context
        word = model.unwrap(observation)
        reading = self.payoff.chart.decode(word)
        reference = self.reference.representation.advance(reference, command, observation)
        predicted = effects.successor_states(self.payoff.transitions, previous, command, states) if states else frozenset()
        compatible = effects.compatible_states(self.payoff.transitions, predicted, reading) if reading is not None else frozenset()
        return word, reading, compatible, reference

    def contradiction(self, context, command, outcome):
        return not outcome.done and bool(context[2]) and not self.advance(context, command, outcome.observation)[2]

    def recurring(self, context, outcomes, reference):
        return all((context, state, reference) in self.scope for state in outcomes)

    def action(self, context, remaining, abort=False):
        if abort:
            return self.fallback
        word, reading, states, reference = context
        neutral = self.reference.action(reference, remaining)
        if not states or self.guard == RAW and word not in self.vocabulary:
            return neutral
        if self.guard == PAIRED:
            outcomes = effects.successor_states(self.payoff.transitions, reading, neutral, states)
            if not self.recurring(reading.context, outcomes, True):
                return neutral
        if self.guard == REFERENCE_MODEL:
            left, right = (effects.successor_states(check, reading, neutral, states) for check in self.checks)
            if len(left) != 1 or left != right:
                return neutral
        command, lower = neutral, 0.
        for action in self.payoff.commands:
            if action == neutral:
                continue
            successors = effects.successor_states(self.payoff.transitions, reading, action, states)
            if self.guard in (SUCCESSOR, PAIRED, REFERENCE_MODEL) and not self.recurring(reading.context, successors, False):
                continue
            score = self.payoff.lower_score(reading.context, action, successors)
            if score > lower:
                command, lower = action, score
        return command
