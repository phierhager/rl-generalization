"""Compute a robust gain frontier when unmodeled successors can cause loss."""

import argparse
from itertools import product
from pathlib import Path

import numpy as np
from scipy.optimize import brentq, linprog, minimize_scalar
from scipy.sparse import coo_matrix

from confirmatory.study import write_csv


CAP = .05
EXIT = (.001, .02)
CREDIT = (1, 2)
CUES = range(len(EXIT))


def states(horizon):
    return ((time, credit, exposed, cue) for time in range(horizon)
            for credit, exposed, cue in product(range(2 * time + 1), (False, True), CUES))


def edge(state, work, horizon):
    time, credit, exposed, cue = state
    hazard = EXIT[cue] if work else 0.
    credit += CREDIT[cue] if work else 0
    first = work and not exposed
    if time + 1 == horizon:
        return hazard, first, (1. - hazard) * credit / (2 * horizon) - hazard, ()
    following = tuple((time + 1, credit, exposed or work, new) for new in CUES)
    return hazard, first, -hazard, following


def shadow_value(horizon, unconditional_price, conditional_price):
    futures = {}
    for state in reversed(tuple(states(horizon))):
        values = []
        for work in (False, True):
            hazard, first, payoff, following = edge(state, work, horizon)
            future = sum(futures[successor] for successor in following) / len(CUES)
            values.append(payoff + (1. - hazard) * future - unconditional_price * hazard
                          - conditional_price * (hazard - CAP * first))
        futures[state] = max(values)
    return sum(futures[0, 0, False, cue] for cue in CUES) / len(CUES) + CAP * unconditional_price


def adaptive(horizon):
    indices = {state: number for number, state in enumerate(states(horizon))}
    columns, rows, weights = [], [], []
    gains, harms, firsts = [], [], []
    for (state, number), work in product(indices.items(), (False, True)):
        hazard, first, gain, following = edge(state, work, horizon)
        column = len(gains)
        rows.append(number)
        columns.append(column)
        weights.append(1.)
        for successor in following:
            rows.append(indices[successor])
            columns.append(column)
            weights.append(-(1. - hazard) / len(CUES))
        gains.append(gain)
        harms.append(hazard)
        firsts.append(first)
    initial = np.zeros(len(indices))
    for cue in CUES:
        initial[indices[0, 0, False, cue]] = 1. / len(CUES)
    balance = coo_matrix((weights, (rows, columns)), shape=(len(indices), len(gains))).tocsr()
    gains, harms, firsts = map(np.asarray, (gains, harms, firsts))
    outcome = linprog(-gains, A_eq=balance, b_eq=initial,
                      A_ub=np.vstack((harms, harms - CAP * firsts)), b_ub=[CAP, 0.], method='highs')
    if not outcome.success:
        raise ValueError(outcome.message)
    prices = -outcome.ineqlin.marginals
    exact = shadow_value(horizon, *prices)
    if not np.isclose(exact, -outcome.fun, atol=1e-10, rtol=0.):
        raise ValueError('independent dynamic programming did not verify the occupancy bound')
    return -outcome.fun, harms @ outcome.x, firsts @ outcome.x


def constant(horizon, work):
    stay = 1. - work * np.mean(EXIT)
    harm = 1. - stay ** horizon
    exposure = 1. - (1. - work) ** horizon
    gain = work * np.mean([(1. - p) * credit for p, credit in zip(EXIT, CREDIT, strict=True)])
    return gain * stay ** (horizon - 1) / 2. - harm, harm, exposure


def blind(horizon):
    def excess(work):
        if not work:
            return float(np.mean(EXIT)) - CAP
        _, harm, exposure = constant(horizon, work)
        return harm / exposure - CAP

    upper = brentq(excess, 0., 1.) if excess(1.) > 0. else 1.
    result = minimize_scalar(lambda work: -constant(horizon, work)[0], bounds=(0., upper), method='bounded')
    choices = [constant(horizon, work) for work in (0., result.x, upper)]
    return max(choices, key=lambda item: item[0])


def evaluate():
    oracle = float(np.mean(CREDIT) / 2.)
    for horizon in (4, 16, 32):
        policies = (('full_when_model_drops_exits', constant(horizon, 1.)),
                    ('constant_rate_certificate', blind(horizon)), ('contextual_certificate', adaptive(horizon)))
        for name, (gain, harm, exposure) in policies:
            yield dict(horizon=horizon, policy=name, worst_case_gain=gain, gain_oracle_share=gain / oracle,
                       unconditional_harm=harm, exposure=exposure,
                       conditional_harm=harm / exposure if exposure else None)


if __name__ == '__main__':
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument('--output', type=Path, required=True)
    args = cli.parse_args()
    write_csv(args.output, list(evaluate()))
