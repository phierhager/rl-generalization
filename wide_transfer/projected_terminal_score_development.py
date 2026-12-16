"""Fit a predictable control variate to the trajectory's whole decision score."""

import argparse
from concurrent.futures import ProcessPoolExecutor
from itertools import product
from pathlib import Path
from statistics import mean

import numpy as np

from confirmatory.study import write_csv
from wide_transfer import conditioned_terminal_score_development as prior


NAMESPACE = 'engineering-projected-terminal-score'
DRAWS = range(2308270, 2308286)
ARMS = 'constant_center', 'state_center', 'projected_score_center'


def fit_projection(records, mean_return, contrast, horizon):
    designs, numerator, denominator = [], [], []
    for public, context, assigned, terminal in records:
        directions = contrast[assigned]
        score = ((public.T @ directions) / horizon) * (terminal-mean_return)
        numerator.extend(np.sum((public @ score)*directions, axis=1) / horizon)
        denominator.extend(np.sum(public**2, axis=1)*np.sum(directions**2, axis=1) / horizon**2)
        designs.extend(context)
    x, cross, scale = map(np.asarray, (designs, numerator, denominator))
    weighted = x * scale[:, None]
    penalty = prior.RIDGE * np.eye(x.shape[1])
    return np.linalg.solve(x.T @ weighted + penalty, x.T @ cross)


def estimate(history, features):
    records = tuple(prior.trajectories(history, features))
    if len(records) != len(history):
        return None
    count, horizon = len(features.commands), features.horizon
    scores = []
    for fold in range(2):
        training = records[fold::2]
        baseline, state, _ = prior.centers(training, count, horizon)
        projected = fit_projection(training, baseline, features.contrast, horizon)
        for public, observed, assigned, terminal in records[1-fold::2]:
            direction = features.contrast[assigned]
            ordinary = np.full(len(assigned), baseline)
            conditional = np.clip(baseline + observed @ state, 0., 1.)
            projection = baseline + np.clip(observed @ projected, -1., 1.)
            centered = [public.T @ ((terminal - center)[:, None] * direction) / horizon
                        for center in (ordinary, conditional, projection)]
            scores.append(np.asarray(centered))
    moments = np.asarray(scores)
    public = np.concatenate(tuple(row[0] for row in records))
    covariance = public.T @ public / (count*horizon**2)
    ridge = prior.representation.PENALTY * np.eye(covariance.shape[0])
    weights = tuple(np.linalg.solve(covariance + ridge, value) for value in moments.sum(axis=0))
    variation = np.mean(np.sum((moments-moments.mean(axis=0))**2, axis=(2, 3)), axis=0)
    return weights, variation


def exact_fixture():
    # The second score shares a component with the first while its scale depends on the first action.
    actions = np.asarray(tuple(product((-1., 1.), repeat=2)))
    first, second = actions.T
    score = np.stack((np.column_stack((first, np.zeros(len(first)))),
                      np.column_stack((.6*second, (1. + .5*first)*second))), axis=1)
    payoff = .5 + .20*first + .17*second + .13*first*second
    g = (payoff - payoff.mean())[:, None] * score.sum(axis=1)
    fitted = np.zeros((len(g), 2))
    means = np.zeros((len(g), 2))
    for time, contexts in enumerate((np.zeros(len(first)), first)):
        for value in np.unique(contexts):
            selected = contexts == value
            term = score[selected, time]
            fitted[selected, time] = np.sum(g[selected]*term) / np.sum(term**2)
            means[selected, time] = payoff[selected].mean() - payoff.mean()
    candidates = (g, g-(means[:, :, None]*score).sum(axis=1), g-(fitted[:, :, None]*score).sum(axis=1))
    expected = g.mean(axis=0)
    variances = tuple(float(np.mean(np.sum((statistic - expected)**2, axis=1))) for statistic in candidates)
    if not all(np.allclose(statistic.mean(axis=0), expected) for statistic in candidates):
        raise ValueError('predictable controls must preserve the exact mean score')
    if not variances[-1] + 1e-3 < min(variances[:-1]):
        raise ValueError('the two-decision fixture must distinguish the variance projections')
    return expected, fitted, variances


def evaluate(case):
    (family, law), draw = case
    previous = prior.representation.previous
    panel = previous.disclosed
    seed = f'{NAMESPACE}:{family}:{law}:{draw}'
    (history, commands, fallback, horizon, _, charges), _ = prior.representation.CREDIT.ordinary.credit.protected_scout(
        panel, (family, law, draw), seed, count=prior.FIT[-1], with_witness=False)
    floor, width = panel.FAMILIES[family].baseline, panel.ceiling(family, law) - panel.FAMILIES[family].baseline
    rows = []
    for count in prior.FIT:
        common = dict(family=family, law=law, draw=draw, fit=count, fit_charge=sum(charges[:count]))
        data = history[:count]
        layout = previous.live.select_layout(data, commands, fallback)
        fit = estimate(data, prior.representation.Features(layout, commands, horizon)) if layout is not None else None
        if fit is None:
            rows.extend(dict(common, arm=arm, identified=False) for arm in ARMS)
            continue
        candidates, variance = fit
        for arm, weights, observed_variance in zip(ARMS, candidates, variance, strict=True):
            policy = previous.live.Policy(layout, weights, commands, fallback)
            (values,), _ = prior.representation.CREDIT.ordinary.gather(panel, family, law, f'{seed}:assessment', (policy,),
                                                                       prior.ASSESS, 'projected_score_assessment')
            rows.append(dict(common, arm=arm, identified=True, score_variance=float(observed_variance),
                             gain=(mean(values)-floor)/width, raw_loss=min(values)<floor))
    return rows


if __name__ == '__main__':
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument('--output', type=Path, required=True)
    cli.add_argument('--workers', type=int, default=4)
    cli.add_argument('--smoke', action='store_true')
    args = cli.parse_args()
    exact_fixture()
    roster = product(prior.CASES, DRAWS[:1] if args.smoke else DRAWS)
    with ProcessPoolExecutor(max_workers=args.workers) as pool:
        write_csv(args.output, [row for group in pool.map(evaluate, roster) for row in group])
