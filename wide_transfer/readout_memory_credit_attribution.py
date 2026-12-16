"""Distinguish representational limits from long-horizon terminal-credit limits."""

import argparse
from collections import Counter
from concurrent.futures import ProcessPoolExecutor
from importlib import import_module
from itertools import product
from pathlib import Path
from statistics import mean

import numpy as np

from confirmatory.study import write_csv
from wide_transfer import live_ordinary_readout_credit_development as live
from wide_transfer import ordinary_readout_credit_development as ordinary
from wide_transfer.command_readout_evidence_development import CONVEYOR, FERMENTER, TRAP
from wide_transfer.live_recipe_excitation_external_tasks import BUOYANCY


NAMESPACE = 'engineering-readout-memory-terminal-credit'
DRAWS, BUDGETS = range(2306090, 2306098), (24, 72)
CASES = ((BUOYANCY, 'stationary'), (BUOYANCY, 'dynamics'), (BUOYANCY, 'objective'),
         (CONVEYOR, 'dynamics'), (TRAP, 'dynamics'), (FERMENTER, 'observation'))
DECAYS = np.array([.50, .85])[:, None]


class Representation:
    def __init__(self, geometry, histories, recurrent):
        self.geometry, self.recurrent = geometry, recurrent
        samples = [self.axes(word) for words, actions, _ in histories for word in words[:len(actions)]
                   if type(word) is int and word >= 0]
        self.width = len(samples[0])
        markers = ((index, Counter(col).most_common(1)[0]) for index, col in enumerate(zip(*samples, strict=True)))
        self.markers = tuple((index, mode) for index, (mode, count) in markers if len(samples) / 2 < count < len(samples))
        self.indices = np.asarray([index for index, _ in self.markers], dtype=int)
        self.sentinels = np.asarray([mode for _, mode in self.markers])
        self.zero = tuple((0.,) * self.width for _ in DECAYS), (0.,) * len(self.markers)

    def axes(self, word):
        _, remainder, _ = self.geometry.separate(word)
        return np.asarray(self.geometry.residual_axes(remainder))

    def start(self, observation):
        return ordinary.credit.returns.unwrap(observation), *self.zero

    def advance(self, state, _command, observation):
        old, smoothed, retained = state
        if self.recurrent and type(old) is int and old >= 0:
            axes = self.axes(old)
            intermittents = axes[self.indices]
            retained = tuple(np.where(intermittents == self.sentinels, retained, intermittents))
            smoothed = tuple(map(tuple, DECAYS * np.asarray(smoothed) + (1. - DECAYS) * axes))
        return ordinary.credit.returns.unwrap(observation), smoothed, retained

    def features(self, state):
        word, smoothed, retained = state
        current = self.geometry.features(word)
        if current is None or not self.recurrent:
            return current
        label = self.geometry.groups[self.geometry.tags[self.geometry.separate(word)[0]]]
        return np.concatenate((current, np.asarray(smoothed).ravel(), retained, np.outer(label, retained).ravel()))


class Policy:
    guards, table = {}, {}

    def __init__(self, representation, weights, commands, fallback):
        self.representation, self.weights = representation, weights
        self.commands, self.fallback = commands, fallback

    def action(self, state, _remaining, abort=False):
        values = self.representation.features(state) if not abort else None
        return self.fallback if values is None else self.commands[int(np.argmax(values @ self.weights))]


def fit(histories, representation, witness, commands, horizon):
    indices = {action: index for index, action in enumerate(commands)}
    identity = np.eye(len(commands))
    contrast = identity - 1. / len(commands)
    admitted, labeled, labels, designs, payouts = [], [], [], [], []
    for words, actions, paid in histories:
        state, privileged = representation.start(words[0]), witness.representation.start(words[0])
        outcome_features, weights = [], []
        for time, action in enumerate(actions):
            features = representation.features(state)
            if features is not None and action in indices:
                admitted.append(features)
                outcome_features.append(features)
                weights.append(contrast[indices[action]])
                selected = witness.action(privileged, horizon - time)
                if selected in indices:
                    labeled.append(features)
                    labels.append(identity[indices[selected]])
            state = representation.advance(state, action, words[time + 1])
            privileged = witness.representation.advance(privileged, action, words[time + 1])
        designs.append((np.asarray(outcome_features).T @ np.asarray(weights) / horizon).ravel())
        payouts.append(paid)

    features, supervision, target = np.asarray(admitted), np.asarray(labeled), np.asarray(labels)
    design = np.asarray(designs)
    design -= design.mean(axis=0)
    response = np.asarray(payouts) - mean(payouts)
    covariance = features.T @ features
    count, dimension = len(design), covariance.shape[0]
    penalty = ordinary.credit.returns.PENALTY * np.eye(dimension)
    score = (design.T @ response).reshape(-1, len(commands)) * count / (count - 1.)
    terminal = np.linalg.solve(covariance / (horizon**2 * len(commands)) + penalty, score)
    labels_fit = np.linalg.solve(supervision.T @ supervision + penalty, supervision.T @ target)
    return terminal, labels_fit


def evaluate(case):
    module, family, law, draw = case
    panel = import_module(module)
    seed = f'{NAMESPACE}:{family}:{draw}'
    (histories, commands, fallback, horizon, witness, lengths), _ = ordinary.credit.protected_scout(
        panel, (family, law, draw), seed, count=max(BUDGETS))
    floor, ceiling = panel.FAMILIES[family].baseline, panel.ceiling(family, law)
    for count in BUDGETS:
        fit_data = histories[:count]
        geometry = live.select_layout(fit_data, commands, fallback)
        if geometry is None:
            continue
        for recurrent in (False, True):
            representation = Representation(geometry, fit_data, recurrent)
            weights = fit(fit_data, representation, witness, commands, horizon)
            for supervision, estimate in zip(('returns', 'witness_labels'), weights, strict=True):
                actor = Policy(representation, estimate, commands, fallback)
                (assessed,), charge = ordinary.gather(panel, family, law, f'{seed}:assessment', (actor,), ordinary.credit.ASSESS,
                                                       'memory_credit_fresh_assessment')
                yield dict(family=family, law=law, draw=draw, fit_resets=count, features=estimate.shape[0],
                           intermittent_axes=len(representation.markers), memory=recurrent, supervision=supervision,
                           train_charge=sum(lengths[:count]), assessment_charge=charge,
                           gain=(mean(assessed) - floor) / (ceiling - floor), raw_loss=min(assessed) < floor)


def run(case):
    return list(evaluate(case))


def cases():
    from wide_transfer import live_recipe_excitation_external as panel

    for (family, law), draw in product(CASES, DRAWS):
        module = panel if family == BUOYANCY else live.readout.FAMILIES[family]
        yield module.__name__, family, law, draw


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output', type=Path, required=True)
    parser.add_argument('--workers', type=int, default=4)
    args = parser.parse_args()
    with ProcessPoolExecutor(max_workers=args.workers) as pool:
        write_csv(args.output, [row for group in pool.map(run, cases()) for row in group])
