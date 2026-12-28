"""Replace noisy trajectory action-covariance terms with conditional randomization moments."""

import argparse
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


NAMESPACE = 'engineering-predictable-terminal-credit'
DRAWS = range(2306050, 2306058)
LAWS = 'stationary', 'dynamics', 'objective'
BUDGETS = 24, 48, 72
ARMS = 'trajectory_covariance', 'conditional_action_covariance'


def fit(histories, geometry, commands, horizon, *, anchor=None):
    action_count = len(commands)
    indices = {action: index for index, action in enumerate(commands)}
    contrast = np.eye(action_count) - 1. / action_count
    observed, designs, gains = [], [], []
    for words, actions, payout in histories:
        pairs = [(geometry.features(word), contrast[indices[action]])
                 for word, action in zip(words[:len(actions)], actions, strict=True) if action in indices]
        retained = [(features, weights) for features, weights in pairs if features is not None]
        features, weights = map(np.asarray, zip(*retained, strict=True))
        observed.append(features)
        designs.append((features.T @ weights / horizon).ravel())
        gains.append(payout)

    matrix, centered = np.asarray(designs), np.asarray(gains) - mean(gains)
    matrix -= matrix.mean(axis=0)
    penalty = ordinary.credit.returns.PENALTY
    standard = matrix.T @ np.linalg.solve(matrix @ matrix.T + penalty * np.eye(len(matrix)), centered)
    score = (matrix.T @ centered).reshape(-1, action_count)
    score *= len(matrix) / (len(matrix) - 1.)
    features = np.concatenate(observed, axis=0)
    covariance = (features.T @ features) / (horizon**2 * action_count)
    system = covariance + penalty * np.eye(covariance.shape[0])
    if anchor is None:
        fitted = (np.linalg.solve(system, score),)
    else:
        right = np.concatenate((score, score + penalty * anchor), axis=1)
        fitted = tuple(np.split(np.linalg.solve(system, right), 2, axis=1))
    return (standard.reshape(-1, action_count), *fitted), covariance.shape[0]


def policies(histories, commands, horizon, fallback):
    geometry = live.select_layout(histories, commands, fallback)
    if geometry is None:
        model = ordinary.credit.returns
        public, weights = model.fit_returns(histories, commands, model.HISTORY, horizon)
        return (model.HistoryPolicy(public, weights, commands, fallback, model.HISTORY),) * 2, 0
    fits, features = fit(histories, geometry, commands, horizon)
    return tuple(live.Policy(geometry, weights, commands, fallback) for weights in fits), features


def evaluate(case):
    module, family, law, draw = case
    panel = import_module(module)
    seed = f'{NAMESPACE}:{family}:{draw}'
    (full, commands, fallback, horizon, _, lengths), _ = ordinary.credit.protected_scout(
        panel, (family, law, draw), seed, count=max(BUDGETS), with_witness=False)
    floor, ceiling = panel.FAMILIES[family].baseline, panel.ceiling(family, law)
    for count in BUDGETS:
        offers, features = policies(full[:count], commands, horizon, fallback)
        for arm, policy in zip(ARMS, offers, strict=True):
            (paid,), charge = ordinary.gather(panel, family, law, f'{seed}:assessment', (policy,), ordinary.credit.ASSESS,
                                               'fresh_covariance_assessment')
            yield dict(family=family, law=law, draw=draw, fit_resets=count, arm=arm, features=features,
                       training_charge=sum(lengths[:count]), assessment_charge=charge,
                       gain=(mean(paid) - floor) / (ceiling - floor), raw_loss=min(paid) < floor)


def run(case):
    return list(evaluate(case))


def fixture():
    effects = [(early, (2 + early) * late) for early, late in product((-1, 1), repeat=2)]
    if mean(a * b for a, b in effects) != 0. or mean((a + b)**2 for a, b in effects) != mean(a*a + b*b for a, b in effects):
        raise ValueError('randomized command contrasts from two distinct decisions must be orthogonal in expectation')


def cases():
    from wide_transfer import live_recipe_excitation_external as panel

    for family, law, draw in product((CONVEYOR, TRAP, FERMENTER, BUOYANCY), LAWS, DRAWS):
        module = panel if family == BUOYANCY else live.readout.FAMILIES[family]
        yield module.__name__, family, law, draw


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output', type=Path, required=True)
    parser.add_argument('--workers', type=int, default=4)
    args = parser.parse_args()
    fixture()
    with ProcessPoolExecutor(max_workers=args.workers) as pool:
        write_csv(args.output, [row for group in pool.map(run, cases()) for row in group])
