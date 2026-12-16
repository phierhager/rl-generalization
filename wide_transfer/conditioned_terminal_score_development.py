"""Estimate a terminal policy gradient with action-conditioned control variates."""

import argparse
from concurrent.futures import ProcessPoolExecutor
from itertools import product
from pathlib import Path
from statistics import mean

import numpy as np

from confirmatory.study import write_csv
from wide_transfer import additive_return_transition_development as representation


NAMESPACE = 'engineering-conditioned-terminal-score'
ARMS = 'constant_center', 'state_center', 'action_augmented_center'
DRAWS = range(2308240, 2308256)
FIT, ASSESS, RIDGE = (24, 48), 24, .10
CASES = tuple(product((representation.previous.FROST, representation.previous.DELTA),
                      ('dynamics', 'objective', 'observation')))


def trajectories(history, features):
    for words, actions, outcome in history:
        retained = [(features.feature(word), features.index[action], time)
                    for time, (word, action) in enumerate(zip(words[:len(actions)], actions, strict=True))
                    if action in features.index and features.feature(word) is not None]
        if not retained:
            return
        frame, index, age = map(np.asarray, zip(*retained, strict=True))
        predictive = np.column_stack((frame, age / features.horizon))
        yield frame, predictive, index, outcome


def centers(rollouts, commands, horizon):
    _, features, actions, values = zip(*rollouts, strict=True)
    reference = mean(values)
    x, labels = np.concatenate(features), np.concatenate(actions)
    target = np.repeat(values, tuple(map(len, features))) - reference
    identity = np.eye(x.shape[1])
    average = np.linalg.solve(x.T @ x / horizon + RIDGE * identity, x.T @ target / horizon)
    residual = target - x @ average
    bank = []
    for command in range(commands):
        selected = labels == command
        sample = x[selected]
        updated = np.linalg.solve(sample.T @ sample / horizon + RIDGE * identity,
                                  sample.T @ residual[selected] / horizon)
        bank.append(average + updated)
    return reference, average, np.asarray(bank).T


def contribution(rollout, fit, *, contrast, uniform, horizon):
    public, features, assigned, terminal = rollout
    mean_return, context, action = fit
    state_mean = np.clip(mean_return + features @ context, 0., 1.)
    forecasts = np.clip(mean_return + features @ action, 0., 1.)
    realized = forecasts[np.arange(len(assigned)), assigned]
    direct = np.repeat(terminal-mean_return, len(assigned))[:, None] * contrast[assigned]
    centered = (terminal-state_mean)[:, None]*contrast[assigned]
    adjusted = (terminal-realized)[:, None]*contrast[assigned] + (forecasts-forecasts.mean(axis=1, keepdims=True))*uniform
    return np.asarray([public.T @ value / horizon for value in (direct, centered, adjusted)])


def estimate(history, features):
    records = tuple(trajectories(history, features))
    if len(records) != len(history):
        return None
    count, horizon = len(features.commands), features.horizon
    scores = []
    for fold in range(2):
        forecast = centers(records[fold::2], count, horizon)
        scores.extend(contribution(rollout, forecast, contrast=features.contrast, uniform=1./count, horizon=horizon)
                      for rollout in records[1-fold::2])
    moments = np.asarray(scores)
    context = np.concatenate(tuple(row[0] for row in records))
    covariance = context.T @ context / (count*horizon**2)
    ridge = representation.PENALTY * np.eye(covariance.shape[0])
    weights = tuple(np.linalg.solve(covariance + ridge, score) for score in moments.sum(axis=0))
    variation = np.mean(np.sum((moments-moments.mean(axis=0))**2, axis=(2, 3)), axis=0)
    return weights, variation


def evaluate(case):
    (family, law), draw = case
    base = representation.previous
    panel = base.disclosed
    seed = f'{NAMESPACE}:{family}:{law}:{draw}'
    (history, commands, fallback, horizon, _, charges), _ = representation.CREDIT.ordinary.credit.protected_scout(
        panel, (family, law, draw), seed, count=FIT[-1], with_witness=False)
    floor = panel.FAMILIES[family].baseline
    width = panel.ceiling(family, law) - floor
    rows = []
    for count in FIT:
        common = dict(family=family, law=law, draw=draw, fit=count, fit_charge=sum(charges[:count]))
        fitting = history[:count]
        layout = base.live.select_layout(fitting, commands, fallback)
        fit = estimate(fitting, representation.Features(layout, commands, horizon)) if layout is not None else None
        if fit is None:
            rows.extend(dict(common, arm=arm, identified=False) for arm in ARMS)
            continue
        candidates, variance = fit
        for arm, weights, observed_variance in zip(ARMS, candidates, variance, strict=True):
            policy = base.live.Policy(layout, weights, commands, fallback)
            (values,), _ = representation.CREDIT.ordinary.gather(panel, family, law, f'{seed}:assessment', (policy,),
                                                                 ASSESS, 'conditional_score_assessment')
            rows.append(dict(common, arm=arm, identified=True, score_variance=float(observed_variance),
                             gain=(mean(values)-floor)/width, raw_loss=min(values)<floor))
    return rows


if __name__ == '__main__':
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument('--output', type=Path, required=True)
    cli.add_argument('--workers', type=int, default=4)
    cli.add_argument('--smoke', action='store_true')
    args = cli.parse_args()
    roster = product(CASES, DRAWS[:1] if args.smoke else DRAWS)
    with ProcessPoolExecutor(max_workers=args.workers) as pool:
        write_csv(args.output, [row for group in pool.map(evaluate, roster) for row in group])
