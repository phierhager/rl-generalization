"""Bound improvement supported by the disclosed supplier visit data and additive constraints."""

import argparse
from pathlib import Path

import numpy as np
from scipy.optimize import linprog

from confirmatory.study import write_csv
from wide_transfer import combined_external_panel as task
from wide_transfer import supplier_visit_weighting_diagnostic as logged
from wide_transfer.combined_external_tasks import JointSupplierOffers
from wide_transfer.guarded_transfer import OPERATIONAL


DRAWS = 12
CREDIT_LOW, CREDIT_HIGH = .93, 1.
MEAN_CREDIT = (CREDIT_LOW + CREDIT_HIGH) / 2.


def interval(objective, matrix, outcomes, bounds):
    lower = linprog(objective, A_ub=matrix, b_ub=outcomes, bounds=bounds, method='highs')
    upper = linprog(-objective, A_ub=matrix, b_ub=outcomes, bounds=bounds, method='highs')
    if not lower.success or not upper.success:
        raise ValueError('the stated additive payoff constraints must admit the observed returns')
    return lower.fun, -upper.fun


def report(output):
    rows = []
    width, jobs = JointSupplierOffers.width, JointSupplierOffers.jobs
    for law in ('stationary', 'objective'):
        world = task.Episodes(task.MEMORY_FAMILY, law, 0, f'controlled-visit-fit:{law}')
        samples, visits = logged.trials(world, DRAWS, f'{law}:assign')
        signs = np.where(logged.fit_signed_visits(samples, visits) >= 0., 1., -1.)
        absent = np.flatnonzero(~np.any(visits * signs > 0., axis=0))
        design = np.column_stack((np.ones(DRAWS), visits))
        payoff = np.array([sample.raw for sample in samples])
        error = width * (CREDIT_HIGH-CREDIT_LOW) / 2.
        matrix = np.vstack((design, -design))
        outcomes = np.concatenate((payoff+error, -payoff+error))
        limit = width / (2 * jobs)
        intercept = world.baseline + width * MEAN_CREDIT / 2.
        anchors = {'known_mean': (intercept, intercept),
                   'bounded_mean': (world.baseline + width*CREDIT_LOW/2., world.baseline + width*CREDIT_HIGH/2.)}
        for anchor, anchor_bounds in anchors.items():
            bounds = [anchor_bounds, *[(-limit, limit)] * len(logged.KEYS)]
            for index in absent:
                objective = np.zeros(design.shape[1])
                objective[index+1] = 2. * signs[index]
                low, high = interval(objective, matrix, outcomes, bounds)
                request, first, second = logged.KEYS[index]
                rows.append(dict(law=law, anchor=anchor, measure='unsupported_command_contrast',
                                 request=request, first_quote=first, second_quote=second,
                                 lower=round(low, 10), upper=round(high, 10)))
            objective = np.concatenate(([1.], signs * jobs / len(logged.KEYS)))
            low, high = interval(objective, matrix, outcomes, bounds)
            rows.append(dict(law=law, anchor=anchor, measure='offered_oracle_gain',
                             lower=round(OPERATIONAL*(low-world.baseline)/width, 10),
                             upper=round(OPERATIONAL*(high-world.baseline)/width, 10)))
    write_csv(output, rows)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output', type=Path, required=True)
    report(parser.parse_args().output)
