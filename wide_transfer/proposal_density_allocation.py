"""Measure the gain available from ideal context allocation at a charged reset budget."""

import argparse
from itertools import product
from pathlib import Path

import numpy as np
from scipy.optimize import minimize

from confirmatory.study import write_csv
from wide_transfer import commitment_slot_return_density as fixed
from wide_transfer import variable_commitment_corrected_density as variable


BUDGETS, RETREAT = (48, 96), 2


def profile_gain(values):
    returns, counts = np.unique(values, return_counts=True)
    intervals = np.diff(returns, prepend=0.)
    tail = np.cumsum(counts[::-1])[::-1] / len(values)
    return intervals, tail


def allocation(profiles, horizon, fits):
    size = len(profiles)
    phases = tuple(map(profile_gain, profiles))
    budget = fits * horizon

    def objective(vector):
        values = [intervals @ -np.expm1(-count * tail) for count, (intervals, tail) in zip(vector[:-1], phases, strict=True)]
        return -float(np.mean(values))

    def derivative(vector):
        values = [intervals @ (tail * np.exp(-count * tail))
                  for count, (intervals, tail) in zip(vector[:-1], phases, strict=True)]
        return -np.asarray([*values, 0.]) / size

    def feasibility(vector):
        accepted, resets = vector[:-1], vector[-1]
        remaining = budget - RETREAT * resets - (horizon - RETREAT) * sum(accepted)
        return np.r_[resets / size - accepted, remaining / horizon]

    starting = np.r_[np.full(size, fits / size), fits]
    result = minimize(objective, starting, jac=derivative, constraints={'type': 'ineq', 'fun': feasibility},
                      bounds=[(0., budget / horizon)] * size + [(1., budget / RETREAT)],
                      method='SLSQP', options={'ftol': 1e-10, 'maxiter': 500})
    if not result.success or np.min(feasibility(result.x)) < -1e-6:
        raise ValueError('the oracle allocation must fit the metered budget')
    accepted, resets = result.x[:-1], result.x[-1]
    probabilities = np.clip(size * accepted / resets, 0., 1.)
    return probabilities, -result.fun


def simulate(profiles, acceptance, horizon, budget, draws, seed):
    rng = np.random.default_rng(seed)
    size = len(profiles)
    lengths = np.asarray(tuple(map(len, profiles)))
    values = np.zeros((size, int(max(lengths))))
    for row, outcomes in enumerate(profiles):
        values[row, :len(outcomes)] = outcomes
    remaining, best = np.full(draws, budget), np.zeros((draws, size))
    while (running := np.flatnonzero(remaining >= horizon)).size:
        all_contexts = rng.integers(size, size=draws)
        scores = values[all_contexts, rng.integers(lengths[all_contexts])]
        context = all_contexts[running]
        observed = scores[running]
        accept = rng.random(draws)[running] < acceptance[context]
        completed_context = context[accept]
        active = running[accept]
        best[active, completed_context] = np.maximum(best[active, completed_context], observed[accept])
        remaining[running] -= np.where(accept, horizon, RETREAT)
    return best.mean(axis=1)


def experiments(draws, seed):
    tasks = {**fixed.TASKS, **{name: variable.design.TASKS[name] for name in variable.design.NOMINATIONS}}
    for index, (family, law) in enumerate(product(tasks, variable.LAWS)):
        task = tasks[family]
        terminal = variable.distribution if family in variable.design.NOMINATIONS else fixed.terminal_values
        profiles = [terminal(task, p, law == 'dynamics', law == 'objective') for p in task.profile_support]
        for fits in BUDGETS:
            selection, upper_model = allocation(profiles, task.horizon, fits)
            key = seed + index * 2 + BUDGETS.index(fits)
            baseline = simulate(profiles, np.ones(len(profiles)), task.horizon, fits * task.horizon, draws, key)
            screened = simulate(profiles, selection, task.horizon, fits * task.horizon, draws, key)
            contrast = screened - baseline
            yield dict(family=family, law=law, charged_budget=fits * task.horizon, unrestricted_resets=fits,
                       draws=draws, minimum_acceptance=float(selection.min()), mean_acceptance=float(selection.mean()),
                       constant_density_gain=float(baseline.mean()), targeted_density_gain=float(screened.mean()),
                       paired_gain=float(contrast.mean()), simulation_error=float(contrast.std(ddof=1) / np.sqrt(draws)),
                       planning_approximation=upper_model)


if __name__ == '__main__':
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument('--draws', type=int, default=2048)
    cli.add_argument('--seed', required=True, type=int)
    cli.add_argument('--output', required=True, type=Path)
    args = cli.parse_args()
    if args.draws <= 1:
        cli.error('use at least two draws for the simulation uncertainty estimate')
    write_csv(args.output, list(experiments(args.draws, args.seed)))
