"""Test whether successful trajectories supply better action credit than a return fit."""

import argparse
from concurrent.futures import ProcessPoolExecutor
from importlib import import_module
from pathlib import Path
from random import Random
from statistics import mean
from unittest.mock import patch

import numpy as np

from confirmatory.study import write_csv
from wide_transfer import observation_memory_lag_development as acquisition
from wide_transfer.observation_payoff_binding_development import ADVANTAGE


original = acquisition.original
RETURN, SUCCESS = 'return_contrast', 'reward_weighted_actions'
SCREENED = 'independently_screened_credit'
NAMESPACE = 'disclosed-credit-from-successful-trajectories'
ENGINEERING, DRAWS = 2292399, tuple(range(2292400, 2292412))
SCREEN = original.binding.SCREEN


def weighted_fit(data, commands, horizon, mode, vocabulary=None, representation=original.fitting.StreamHistory,
                 supported=None):
    history, existing, features = BASE_FIT(data, commands, horizon, mode, vocabulary, representation, supported)
    payouts = np.asarray([raw for _, _, raw in data])
    weights = np.maximum(0., payouts - np.median(payouts))
    if not np.any(weights):
        return history, existing, features
    weights = np.sqrt(len(weights) * weights / weights.sum())
    rows, actions = [], []
    for (observations, pressed, _), block, weight in zip(data, features, weights, strict=True):
        if weight == 0.:
            continue
        choices = [history.commands[command] for age, command in enumerate(pressed)
                   if command in history.commands and (supported is None or observations[age] in supported)]
        rows.append(block * weight)
        actions.append(history.actions[choices] * weight)
    design, target = np.vstack(rows), np.vstack(actions)
    gram = design.T @ design + original.fitting.diagnostic.RIDGE * np.eye(design.shape[1])
    return history, np.linalg.solve(gram, design.T @ target), features


BASE_FIT = original.fitting.fit_terminal


def capture_policy(case):
    """Retain the fitted long-history policy from the balanced-logging arm."""
    fit = original.evaluate
    trial_class = original.binding.comparison.evidence.Trials
    gather = trial_class.gather
    retained = []

    def evaluate(identity):
        policies = []

        def remember(trials, policy, count, stage):
            if stage == 'assessment':
                policies.append(policy)
            return gather(trials, policy, count, stage)

        with patch.object(trial_class, 'gather', remember):
            rows = fit(identity)
        if original.Coordinated is acquisition.BalancedLags and not rows[0]['refused']:
            retained.extend(policy for row, policy in zip(rows, policies, strict=True)
                            if (row['assignment'], row['representation'], row['evidence']) ==
                            (original.PAIRED, original.LONG, original.TERMINAL))
        return rows

    with patch.object(original, 'evaluate', evaluate):
        rows = acquisition.compare(case)
    if len(retained) != int(not rows[0]['refused']):
        raise ValueError('a qualified treatment must give the screen one frozen candidate')
    return rows, next(iter(retained), None)


def screen(case, policies):
    name, (family, law, draw) = case
    panel = import_module(name)
    seed = f'{NAMESPACE}:{family}:{draw}:credit-screen'
    order = [RETURN, SUCCESS] * (SCREEN // 2)
    Random(f'{seed}:order').shuffle(order)

    def collect(trials, _capability):
        scores = {arm: [] for arm in policies}
        for arm in order:
            checked = trials.sample(policies[arm], 'credit_comparison')
            if checked is None:
                raise ValueError('the paired screen needs every authenticated comparison')
            scores[arm].append(checked[1])
        return {arm: mean(values) for arm, values in scores.items()}

    payouts, charge = original.binding.comparison.protected(panel, family, law, seed, SCREEN, collect)
    floor = panel.FAMILIES[family].baseline
    selected = SUCCESS if payouts[SUCCESS] - payouts[RETURN] >= ADVANTAGE * (1. - floor) else RETURN
    return selected, charge, payouts


def compare(case):
    with patch.object(acquisition, 'NAMESPACE', NAMESPACE):
        prior, return_policy = capture_policy(case)
        with patch.object(original.fitting, 'fit_terminal', weighted_fit):
            weighted, success_policy = capture_policy(case)
    invariant = ('family', 'law', 'logger', 'representation', 'evidence', 'fit_charge', 'fit_sha256',
                 'above_reference_fit', 'mean_fit_gain')
    rows = []
    for control, changed in zip(prior, weighted, strict=True):
        if any(control.get(key) != changed.get(key) for key in invariant):
            raise ValueError('both credit rules must fit the same protected trajectories')
        if control['evidence'] == original.TERMINAL:
            rows.extend((dict(control, credit=RETURN), dict(changed, credit=SUCCESS)))
        elif control != changed:
            raise ValueError('the public-witness fit is a common diagnostic')
    opponents = {row['credit']: row for row in rows if row['logger'] == acquisition.BALANCED
                 and row['representation'] == original.LONG}
    if return_policy is None:
        return [*rows, dict(opponents[RETURN], credit=SCREENED, screen_charge=0)]
    selected, charge, payouts = screen(case, {RETURN: return_policy, SUCCESS: success_policy})
    return [*rows, dict(opponents[selected], credit=SCREENED, selected_credit=selected, screen_charge=charge,
                       screen_return=payouts[RETURN], screen_weighted=payouts[SUCCESS])]


if __name__ == '__main__':
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument('--first-draw', type=int, required=True)
    cli.add_argument('--draws', type=int, default=len(DRAWS))
    cli.add_argument('--workers', type=int, default=4)
    cli.add_argument('--output', type=Path, required=True)
    args = cli.parse_args()
    with ProcessPoolExecutor(max_workers=args.workers) as pool:
        rows = [row for batch in pool.map(compare, original.cases(args.first_draw, args.draws)) for row in batch]
    write_csv(args.output, rows)
