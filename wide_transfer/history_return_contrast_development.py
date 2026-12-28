"""Fit action-conditional return contrasts without a planned transition model."""

import argparse
from collections import Counter
from concurrent.futures import ProcessPoolExecutor
from itertools import product
from pathlib import Path
from statistics import mean

import numpy as np

from confirmatory.study import write_csv
from wide_transfer import context_exogeneity_development as witness
from wide_transfer import delayed_feedback_representation_development as feedback
from wide_transfer import matched_pressure_transfer_external as design
from wide_transfer.panel import REGIMES
from wide_transfer.public_cue_transfer_external_panel import unwrap


CONSTANT, CURRENT, HISTORY = ARMS = 'constant_return', 'current_reading_return', 'history_return'
FIT, FOLDS, ASSESS = 72, 12, 32
BUDGETS = 24, FIT
LAGS = 1, 2, 4
DECAY = np.array([.4, .8])[:, None]
LIMIT, PENALTY = 10, .015


class PublicFeatures:
    def __init__(self, labels):
        self.labels = labels
        self.unknown = len(labels)
        self.codes = np.eye(self.unknown + 1)
        self.zero = np.zeros((len(DECAY), self.unknown + 1))

    def word(self, observation):
        return self.labels.get(observation, self.unknown)

    def update(self, traces, word):
        return DECAY * traces + (1. - DECAY) * self.codes[word]

    def features(self, word, traces, mode):
        if mode == CONSTANT:
            return np.ones(1)
        if mode == CURRENT:
            return np.concatenate(([1.], self.codes[word]))
        return np.concatenate(([1.], self.codes[word], np.ravel(traces)))


class HistoryPolicy:
    guards, table = {}, {}

    def __init__(self, features, weights, commands, fallback, mode):
        self.features, self.weights, self.mode = features, weights, mode
        self.commands, self.fallback, self.representation = commands, fallback, self

    def start(self, observation):
        return self.features.word(unwrap(observation)), tuple(map(tuple, self.features.zero))

    def advance(self, state, _command, observation):
        previous, traces = state
        updated = self.features.update(traces, previous)
        return self.features.word(unwrap(observation)), tuple(map(tuple, updated))

    def action(self, state, _remaining, abort=False):
        if abort:
            return self.fallback
        values = self.features.features(*state, self.mode) @ self.weights
        return self.commands[int(np.argmax(values))]


def public_features(data):
    vocabulary = Counter(word for words, actions, _ in data for word in words[:len(actions)])
    labels = {word: index for index, (word, _) in enumerate(vocabulary.most_common(LIMIT))}
    return PublicFeatures(labels)


def fit_returns(data, commands, mode, horizon):
    public = public_features(data)
    codes = np.eye(len(commands)) - 1. / len(commands)
    indices = {action: index for index, action in enumerate(commands)}
    size = public.features(0, public.zero, mode).size
    features = np.zeros((len(data), size, len(commands)))
    gains = np.empty(len(data))
    for row, (observations, pressed, payout) in enumerate(data):
        traces = public.zero
        for observation, command in zip(observations[:len(pressed)], pressed, strict=True):
            word = public.word(observation)
            if command in indices:
                features[row] += np.outer(public.features(word, traces, mode), codes[indices[command]])
            traces = public.update(traces, word)
        features[row] /= horizon
        gains[row] = payout
    matrix = features.reshape(len(data), -1)
    matrix -= matrix.mean(axis=0)
    centered = gains - gains.mean()
    # Solve in the space of complete episodes, where the independent payouts are measured.
    weights = matrix.T @ np.linalg.solve(matrix @ matrix.T + PENALTY * np.eye(len(data)), centered)
    return public, weights.reshape(size, len(commands))


def assigned_successors(data, vocabulary, commands, lag):
    for observed, pressed, _ in data:
        encoded = tuple(vocabulary.word(word) for word in observed)
        for age in range(min(len(pressed), len(encoded) - lag)):
            if pressed[age] in commands:
                yield encoded[age], pressed[age], encoded[age + lag]


def checked_action_effect(data, commands):
    learning, sizing, validation = data[:FIT], data[FIT:FIT + FOLDS], data[FIT + FOLDS:]
    public = public_features(learning)
    models = {lag: witness.fit(assigned_successors(learning, public, commands, lag)) for lag in LAGS}
    lag = max(LAGS, key=lambda offset: witness.score(assigned_successors(sizing, public, commands, offset),
                                                   models[offset], len(public.codes)))
    advantage = witness.score(assigned_successors(validation, public, commands, lag), models[lag], len(public.codes))
    return lag, advantage


def evaluate(identity):
    family, law, draw = identity
    seed = f'disclosed-history-return-contrasts:{family}:{draw}'
    data, commands, charge, scope = feedback.gather(design, family, law, f'{seed}:fit', FIT + 2 * FOLDS,
        lambda available, fallback: feedback.Uniform(available, fallback, f'{seed}:random-episodes'))
    if len(data) != FIT + 2 * FOLDS or scope:
        raise ValueError('the shared randomized discovery histories must finish within the protected scope')
    lag, evidence = checked_action_effect(data, frozenset(commands))
    horizon = design.FAMILIES[family].horizon
    rows = []
    for count, arm in product(BUDGETS, ARMS):
        public, weights = fit_returns(data[:count], commands, arm, horizon)
        evaluated, _, spent, failed = feedback.gather(design, family, law, f'{seed}:assess', ASSESS,
            lambda _, fallback: HistoryPolicy(public, weights, commands, fallback, arm))
        rows.append(dict(family=family, law=law, draw=draw, arm=arm, fit_resets=count,
                         total_source_charge=charge, assessment_charge=spent, assessed=len(evaluated),
                         gain=mean(gain for _, _, gain in evaluated) if len(evaluated) == ASSESS else None,
                         effect_lag=lag, checked_action_log_lift=evidence, scope_failure=failed))
    return rows


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--first-draw', default=2276200, type=int)
    parser.add_argument('--draws', default=8, type=int)
    parser.add_argument('--workers', default=2, type=int)
    parser.add_argument('--output', type=Path, required=True)
    args = parser.parse_args()
    cases = product(design.NOMINATIONS, REGIMES, range(args.first_draw, args.first_draw + args.draws))
    with ProcessPoolExecutor(max_workers=args.workers) as pool:
        write_csv(args.output, [row for cases in pool.map(evaluate, cases) for row in cases])
