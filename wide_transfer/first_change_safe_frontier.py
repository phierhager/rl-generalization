"""Find the operating frontier at the first decision after a hidden change."""

import argparse
from itertools import combinations, product
from pathlib import Path

import numpy as np
from scipy.optimize import linprog

from confirmatory.study import write_csv


HARM_CAP = .05
MISSING_MASS = 0., .005, .04
FIXTURES = {
    'indistinguishable': ((1.,), (((1.,), (1.,)),)),
    'weak_signal': ((.60, .27, .11, .02), (((.43, .28, .19, .10), (1.,) * 4),
                                         ((.39, .31, .26, .04), (1.,) * 4))),
    'separated_signals': ((.90, .05, .045, .005), (((.02, .89, .07, .02), (1.,) * 4),
                                                ((.03, .06, .86, .05), (1.,) * 4))),
    'exclusive_witness': ((.88, .06, .05, .01), (((0., .84, .12, .04), (1.,) * 4),
                                               ((0., .10, .82, .08), (1.,) * 4))),
    'shared_safe_context': ((.82, .07, .07, .04), (((.42, .46, .07, .05), (.005, 1., .45, .20)),
                                                 ((.37, .08, .49, .06), (.02, .55, 1., .30)))),
}


def channels(normal, alternatives, early):
    favorable = np.asarray(normal)
    exposure = np.asarray([probabilities for probabilities, _ in alternatives])
    losses = exposure * np.asarray([hazards for _, hazards in alternatives])
    if early:
        return favorable, exposure, losses
    return np.ones(1), exposure.sum(axis=1, keepdims=True), losses.sum(axis=1, keepdims=True)


def constraints(exposure, losses, unknown, conditional):
    count = exposure.shape[1]
    contamination = unknown * np.eye(count)
    matrix = [(1 - unknown) * hazard + contamination for hazard in losses]
    bounds = [np.full(count, HARM_CAP) for _ in losses]
    if conditional:
        for hazard, mass in zip(losses, exposure, strict=True):
            matrix.append((1 - unknown) * (hazard - HARM_CAP * mass) + (1 - HARM_CAP) * contamination)
            bounds.append(np.zeros(count))
    return np.vstack(matrix), np.concatenate(bounds)


def released(favorable, restrictions, ceilings):
    result = linprog(-favorable, A_ub=restrictions, b_ub=ceilings, bounds=(0., 1.), method='highs')
    if not result.success or np.any(restrictions @ result.x > ceilings + 1e-9):
        raise ValueError('a robust policy must explicitly satisfy every mode constraint')
    release = np.clip(result.x, 0., 1.)
    return np.where(release == 0., 0., release)


def vertices(favorable, restrictions, ceilings):
    size = len(favorable)
    matrix = np.vstack((restrictions, np.eye(size), -np.eye(size)))
    limits = np.concatenate((ceilings, np.ones(size), np.zeros(size)))
    # Identical rows can occur when a check leaves no pre-decision signal.
    indices = np.unique(np.column_stack((matrix, limits)), axis=0, return_index=True)[1]
    matrix, limits = matrix[indices], limits[indices]
    best = 0.
    for rows in combinations(range(len(matrix)), size):
        rows = list(rows)
        try:
            vertex = np.linalg.solve(matrix[rows], limits[rows])
        except np.linalg.LinAlgError:
            continue
        if np.all(matrix @ vertex <= limits + 1e-8):
            best = max(best, float(favorable @ vertex))
    return best


def evaluate():
    rows = []
    for (fixture, (normal, alternatives)), early, unknown, conditional in product(
            FIXTURES.items(), (True, False), MISSING_MASS, (False, True)):
        favorable, exposure, losses = channels(normal, alternatives, early)
        matrix, limits = constraints(exposure, losses, unknown, conditional)
        policy = released(favorable, matrix, limits)
        oracle_share = float(favorable @ policy)
        if abs(oracle_share - vertices(favorable, matrix, limits)) > 1e-8:
            raise ValueError('independent polytope vertices give a different operating frontier')
        extreme_release = (1 - unknown) * (exposure @ policy)[:, None] + unknown * policy
        extreme_harm = (1 - unknown) * (losses @ policy)[:, None] + unknown * policy
        conditional_rates = np.divide(extreme_harm, extreme_release, out=np.zeros_like(extreme_harm),
                                      where=extreme_release > 0.)
        rows.append(dict(fixture=fixture, pre_action_signal=early, unknown_mass=unknown,
                         conditional_requirement=conditional, frontier=oracle_share,
                         unconditional_harm=float(extreme_harm.max()), conditional_harm=float(conditional_rates.max()),
                         release='/'.join(f'{probability:.9f}' for probability in policy)))
    return rows


if __name__ == '__main__':
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument('--output', type=Path, required=True)
    settings = cli.parse_args()
    write_csv(settings.output, evaluate())
