"""Compute policy gain guarantees from exact partial payoff summaries."""

import argparse
from itertools import permutations, product
from pathlib import Path
from statistics import mean

import numpy as np
from scipy.optimize import linprog

from confirmatory.study import write_csv
from wide_transfer.live_selective_serial_recovery_external_tasks import native_merits, relay_score


def marginal_matrix(programs):
    """One incidence row for each slot and command, across valid complete programs."""
    size = len(programs[0])
    return np.array([[float(plan[slot] == command) for plan in programs]
                     for slot in range(size) for command in sorted({plan[slot] for plan in programs})])


def rank(points, candidates):
    maximum = max(points[choice] for choice in candidates)
    return min(choice for choice in candidates if points[choice] >= maximum - 1.e-12)


def linear_bound(objective, evidence, observed):
    result = linprog(objective, A_eq=evidence, b_eq=observed, bounds=(0., 1.), method='highs')
    if not result.success or max(abs(evidence @ result.x - observed)) > 1.e-8:
        raise ValueError('the true payoff table is feasible under each exact evidence scope')
    return float(result.fun)


def bounds(evidence, truth):
    size = len(truth)
    eye = np.eye(size)
    observed = evidence @ truth
    lower = np.array([linear_bound(objective, evidence, observed) for objective in eye])
    minimize_maximum = linprog(np.r_[np.zeros(size), 1.], A_eq=np.c_[evidence, np.zeros(len(evidence))],
                               b_eq=observed, A_ub=np.c_[eye, -np.ones(size)], b_ub=np.zeros(size),
                               bounds=(0., 1.), method='highs')
    if not minimize_maximum.success:
        raise ValueError('the robust program game must admit a minimax solution')
    mixing = -minimize_maximum.ineqlin.marginals
    worst_mixture = linear_bound(mixing, evidence, observed)
    if abs(mixing.sum() - 1.) > 1.e-8 or abs(worst_mixture - minimize_maximum.fun) > 1.e-8:
        raise ValueError('a valid randomized program must attain the minimax payoff')
    if lower.max() > worst_mixture + 1.e-8:
        raise ValueError('the mixed guarantee must include all deterministic strategies')
    projection = np.linalg.lstsq(evidence, observed, rcond=None)[0]
    candidate = rank(projection, tuple(range(size)))
    robust = rank(lower, tuple(range(size)))
    return dict(nominal_estimate=projection[candidate], nominal_gain=truth[candidate], nominal_lower=lower[candidate],
                deterministic_lower=lower[robust], deterministic_gain=truth[robust], randomized_lower=worst_mixture,
                randomized_gain=float(mixing @ truth))


def plan_tables():
    native = tuple(product(range(3), repeat=2))
    for law in ('stationary', 'objective', 'dynamics'):
        yield f'cribbage_{law}', native, np.array([native_merits(packet, law) for packet in range(192)])
    relay = tuple(permutations(range(4)))
    for law in ('objective', 'stationary'):
        values = np.array([[relay_score((template, 0, 0), plan, law) for plan in relay] for template in range(5)])
        yield f'relay_{law}', relay, values / values.max(axis=1)[:, None]


def assess(case, programs, payoffs):
    base = marginal_matrix(programs)
    eye = np.eye(len(programs))
    candidates = tuple(range(len(programs)))
    projections = np.linalg.lstsq(base, base @ payoffs.T, rcond=None)[0].T
    common = rank(projections.mean(axis=0), candidates)
    measurements = []
    for truth in payoffs:
        evidence = base
        available = candidates
        per_context = {'marginals': bounds(evidence, truth), 'common_plan': bounds(np.vstack([base, eye[common]]), truth)}
        for elapsed in (1, 2, 3):
            predictors = np.linalg.lstsq(evidence, evidence @ truth, rcond=None)[0]
            selected = rank(predictors, available)
            available = tuple(choice for choice in available if choice != selected)
            evidence = np.vstack([evidence, eye[selected]])
            if elapsed in (1, 3):
                per_context[f'directed_{elapsed}'] = bounds(evidence, truth)
        measurements.append(per_context)
    for name in ('marginals', 'common_plan', 'directed_1', 'directed_3'):
        table = [row[name] for row in measurements]
        yield dict(case=case, evidence=name, contexts=len(payoffs), programs=len(programs),
                   **{key: mean(row[key] for row in table) for key in table[0]})


def calculate():
    for case in plan_tables():
        yield from assess(*case)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output', type=Path, required=True)
    args = parser.parse_args()
    write_csv(args.output, list(calculate()))
