"""Fit programs from pooled returns and bound only their selected payoff direction."""

import argparse
from math import log, sqrt
from pathlib import Path

import numpy as np
from scipy import sparse
from scipy.linalg import cho_factor, cho_solve
from scipy.optimize import linprog

from confirmatory.study import write_csv
from wide_transfer.cribbage_packet_evidence import PACKETS, PAIRS, logged_rows
from wide_transfer.live_selective_serial_recovery_external_tasks import PublicCribbage, native_merits


MIN_GRADE = .985
RESERVED = 2341399
BUDGETS = 96, 192, 384, 768
SCOUT, TURN, REVIEW = 64, 16, 64
RIDGE = .022
DIRECT_TAIL = .05 / (2 * len(BUDGETS))


def one_hot(labels, columns, scale):
    coordinates = np.arange(len(labels)), labels
    return sparse.csr_matrix((np.full(len(labels), scale), coordinates), shape=(len(labels), columns))


def program_features():
    packet = np.repeat(np.arange(PACKETS), PAIRS)
    program = np.tile(np.arange(PAIRS), PACKETS)
    total = PACKETS * PAIRS
    return sparse.hstack((one_hot(program, PAIRS, .60), one_hot(packet, PACKETS, .55),
                         one_hot(np.arange(total), total, .70)), format='csr')


def records(packets, choices, grades, true_payoff):
    exposures = logged_rows(packets, choices, np.ones_like(grades))
    observed = np.mean(grades * true_payoff[packets, choices], axis=1)
    return exposures, observed


def posterior(exposures, observed, basis):
    features = exposures @ basis
    gram = (features @ features.T).toarray()
    gram.flat[::len(observed) + 1] += RIDGE
    return features, cho_factor(gram), observed - observed.mean(), observed.mean()


def fit(engine, basis):
    features, factor, residual, center = engine
    predicted = center + basis @ (features.T @ cho_solve(factor, residual))
    return predicted.reshape(PACKETS, PAIRS)


def search(engine, basis, count, random):
    features, factor, response, center = engine
    theta = random.normal(size=(basis.shape[1], count))
    noise = np.sqrt(RIDGE) * random.normal(size=(features.shape[0], count))
    residual = response[:, None] - features @ theta - noise
    forecast = center + basis @ (theta + features.T @ cho_solve(factor, residual))
    return forecast.reshape(PACKETS, PAIRS, count).argmax(axis=1)


def lower(exposures, observed, direction):
    endpoints = np.r_[observed / MIN_GRADE, -observed]
    inequalities = sparse.vstack((exposures, -exposures), format='csr')
    result = linprog(direction, A_ub=inequalities, b_ub=endpoints, bounds=(0., 1.), method='highs')
    if result.status == 2:
        return None
    if not result.success or np.max(inequalities @ result.x - endpoints) > 1.e-8:
        raise ValueError('the bounded payoff certificate requires a feasible optimizer')
    multipliers = result.ineqlin.marginals
    residual = direction - inequalities.T @ multipliers
    dual = float(endpoints @ multipliers + np.minimum(0., residual).sum())
    if np.max(multipliers) > 1.e-8 or abs(result.fun - dual) > 1.e-8:
        raise ValueError('the observed-return constraints must attain the certified gain bound')
    return max(0., dual)


def direct_check(returns):
    mean_grade = (MIN_GRADE + 1.) / 2
    radius = sqrt(log(1. / DIRECT_TAIL) / (2 * len(returns)))
    return max(0., (float(returns.mean()) - radius) / mean_grade)


def calculate():
    truth = np.array([native_merits(packet, 'actions') for packet in range(PACKETS)])
    rng = np.random.default_rng(RESERVED)
    shape = (max(BUDGETS) + REVIEW, PublicCribbage.lots)
    packets = rng.integers(PACKETS, size=shape)
    uniform = rng.integers(PAIRS, size=shape)
    grades = rng.uniform(MIN_GRADE, 1., size=shape)
    active, proposal_rng = uniform.copy(), np.random.default_rng(RESERVED)
    basis = program_features()
    for index in range(SCOUT, max(BUDGETS), TURN):
        x, y = records(packets[:index], active[:index], grades[:index], truth)
        assignments = search(posterior(x, y, basis), basis, TURN, proposal_rng)
        active[index:index + TURN] = assignments[packets[index:index + TURN], np.arange(TURN)[:, None]]
        if index + TURN not in BUDGETS:
            continue
        count = index + TURN
        for exploration, choices in (('uniform', uniform), ('posterior', active)):
            x, y = records(packets[:count], choices[:count], grades[:count], truth)
            forecast = fit(posterior(x, y, basis), basis)
            selected = forecast.argmax(axis=1)
            direction = np.zeros_like(truth)
            direction[np.arange(PACKETS), selected] = 1. / PACKETS
            predicted = float((direction * forecast).sum())
            unreviewed = lower(x, y, direction.ravel())
            recent = slice(count, count + REVIEW)
            for assay, assigned in (('untargeted', uniform[recent]), ('targeted', selected[packets[recent]])):
                check_x, check_y = records(packets[recent], assigned, grades[recent], truth)
                checked = lower(sparse.vstack((x, check_x), format='csr'), np.r_[y, check_y], direction.ravel())
                actual = float((direction * truth).sum())
                if checked is None or unreviewed is None or not unreviewed - 1.e-8 <= checked <= actual + 1.e-8:
                    raise ValueError('each declared pooled-return constraint must retain the true payoff')
                yield dict(draw=RESERVED, fit=count, review=REVIEW, exploration=exploration, assay=assay,
                           predicted=predicted, exact_gain=actual, unreviewed_lower=unreviewed, final_lower=checked,
                           budget_ratio=max(0., 1. - checked / predicted) if predicted > 0. else None,
                           direct_lower=direct_check(check_y) if assay == 'targeted' else None,
                           interactions=(count + REVIEW) * (PublicCribbage.horizon + 1))


if __name__ == '__main__':
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument('--output', type=Path, required=True)
    args = cli.parse_args()
    write_csv(args.output, list(calculate()))
