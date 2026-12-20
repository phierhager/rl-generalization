"""Optimize zero-loss pressure schedules at a specified adverse severity."""

import argparse
from itertools import product
from math import ceil, exp, log
from pathlib import Path

import numpy as np
from scipy.optimize import minimize

from confirmatory.study import write_csv
from wide_transfer.pressure_audit_dominance import STRESS, design


def catalogue():
    family = next(iter(design.NOMINATIONS))
    world = design.Episodes(family, 'stationary', 0, 'threshold-pressure-mode-catalogue')
    try:
        modes = world.pressure_capability().catalogue
        active = [index for index, upper in enumerate(modes.stratum_harm_upper) if upper > 0.]
        pressure = np.asarray([[row[index] for index in active]
                               for name, row in zip(modes.names, modes.mixtures, strict=True) if name != modes.ordinary])
        ordinary = np.asarray([modes.mixtures[modes.names.index(modes.ordinary)][index] for index in active])
    finally:
        world.close()
    if pressure.shape != (3, 3) or np.any(ordinary > pressure.min(axis=0)):
        raise ValueError('ordinary trials must be dominated by the protected mixture modes')
    return pressure


def loss(modes, counts, hazards):
    return -np.log1p(-(modes @ hazards)) @ counts


def mixed_minimum(modes, counts, mass):
    """Return primal and supporting-hyperplane bounds for the least detectable mixture."""
    initial = np.full(3, mass / 3.)

    def gradient(hazards):
        return (counts / (1. - modes @ hazards)) @ modes

    answer = minimize(lambda q: loss(modes, counts, q), initial, jac=gradient,
        constraints=[dict(type='eq', fun=lambda q: q.sum() - mass, jac=lambda _: np.ones(3))],
        bounds=[(0., mass)] * 3, method='SLSQP', options={'ftol': 1.e-13, 'maxiter': 256})
    if not answer.success:
        raise ValueError(f'failed to find the least-detectable pressure mixture: {answer.message}')
    witness = np.maximum(0., answer.x)
    witness *= mass / witness.sum()
    high = float(loss(modes, counts, witness))
    slope = gradient(witness)
    low = high + mass * float(slope.min()) - float(slope @ witness)
    if high - low > 1.e-6:
        raise ValueError('pressure-mixture optimum needs a tight supporting certificate')
    return low, high, witness


def integer_counts(total):
    return ((first, second, total - first - second)
            for first in range(total + 1) for second in range(total - first + 1))


def minimum_schedule(modes, mass, unmixing, lower, upper, witnesses, limit):
    least_per_reset = min(max(-np.log1p(-(modes @ q))) for q in witnesses)
    first = ceil((lower - 1.e-10) / least_per_reset)
    for total in range(first, limit):
        for counts in integer_counts(total):
            if min(loss(modes, counts, q) for q in witnesses) < lower - 1.e-10:
                continue
            if unmixing:
                robust = min(loss(modes, counts, q) for q in witnesses)
                if robust + 1.e-10 >= upper:
                    return counts, exp(-robust)
                raise ValueError('axis-wise minimum must have an exact finite comparison')
            robust, witness_loss, current_worst = mixed_minimum(modes, np.asarray(counts), mass)
            if robust + 1.e-10 >= upper:
                return counts, exp(-robust)
            if witness_loss >= lower - 1.e-10:
                raise ValueError('unresolved comparison between the old and replacement schedules')
            witnesses.append(current_worst)
    return None


def optimize(modes, severity, category):
    original = np.full(3, STRESS)
    axis = category == 'one_severe_stratum'
    mass = severity if axis else 3. * severity
    witnesses = list(np.eye(3) * mass)
    if axis:
        lower = upper = min(loss(modes, original, q) for q in witnesses)
    else:
        lower, upper, original_worst = mixed_minimum(modes, original, mass)
        witnesses.extend((np.full(3, severity), original_worst))
    replacement = minimum_schedule(modes, mass, axis, lower, upper, witnesses, sum(original))
    counts, bound = replacement if replacement else (tuple(original), exp(-lower))
    return counts, exp(-lower), bound


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output', type=Path, required=True)
    args = parser.parse_args()
    modes = catalogue()
    table = []
    for severity, category in product((.02, .05, .10, .20), ('one_severe_stratum', 'mean_over_strata')):
        schedule, previous, bounded = optimize(modes, severity, category)
        table.append(dict(severity=severity, criterion=category, mode_1=int(schedule[0]),
                          mode_2=int(schedule[1]), mode_3=int(schedule[2]), resets=sum(schedule),
                          prior_resets=3 * STRESS, prior_worst_miss=previous, replacement_worst_miss_upper=bounded))
    severity = .05
    mass = 3. * severity
    bound = -log(.05)
    prior, _, worst = mixed_minimum(modes, np.full(3, STRESS), mass)
    witnesses = [*(np.eye(3) * mass), np.full(3, severity), worst]
    replacement = minimum_schedule(modes, mass, False, bound, bound, witnesses, 6 * STRESS)
    if replacement is None:
        raise ValueError('the prespecified mean-risk alternative must reach a five-percent miss limit')
    schedule, miss = replacement
    table.append(dict(severity=severity, criterion='mean_over_strata_miss_at_most_05', mode_1=int(schedule[0]),
                      mode_2=int(schedule[1]), mode_3=int(schedule[2]), resets=sum(schedule),
                      prior_resets=3 * STRESS, prior_worst_miss=exp(-prior), replacement_worst_miss_upper=miss))
    write_csv(args.output, table)
