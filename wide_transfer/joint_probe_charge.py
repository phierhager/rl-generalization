"""Lower-bound protected query cost for a bank of decisions across finite laws."""

import argparse
from itertools import combinations, permutations
from pathlib import Path

import numpy as np
from scipy.optimize import linprog
from scipy.special import rel_entr

from confirmatory.study import write_csv
from frontier import SHIFT_RADIUS, SOURCE_RETENTION, TASKS
from wide_transfer.adaptive_probe_columns import solve
from wide_transfer.decision_separation import Alternatives, common_frontier
from wide_transfer.offline_decision_separation import CHANGED_ACTIONS, nondominated, single_shift_alternatives
from wide_transfer.protected_decision_frontier import Probe


CHARGE_LIMIT = 65_536
RISK = .05


def charge_lower(alternatives, success, price, target, risk=RISK):
    """Return a necessary interaction budget through CHARGE_LIMIT.

    Each probe has a known cost and a strictly interior Bernoulli law on an
    independent reset. The bound allows adaptive queries and stopping. None
    means the relaxed constraints already rule out the entire charge range.
    """
    worlds = len(alternatives.gain)
    price, success = np.asarray(price, dtype=float), np.asarray(success, dtype=float)
    if (price.ndim != 1 or not price.size or success.shape != (worlds, price.size)
            or not np.isfinite(price).all() or not np.isfinite(success).all()
            or np.any(price <= 0.) or np.any((success <= 0.) | (success >= 1.))
            or not 0. <= target <= 1.):
        raise ValueError('require common full-support probe laws, positive charges, and an oracle fraction')
    probability = np.stack((success, 1. - success), axis=-1)
    information = rel_entr(probability[:, None], probability[None, :]).sum(axis=-1) / price
    return bound_from_information(alternatives, information, target, risk, common_support=True)


def bound_from_information(alternatives, information, target, risk=RISK, *, common_support=False):
    """Use a simultaneous upper bound on the divergence in each ordered direction per interaction."""
    worlds, policies = alternatives.gain.shape
    information = np.asarray(information, dtype=float)
    if (information.ndim != 3 or information.shape[:2] != (worlds, worlds) or not information.shape[-1]
            or np.isnan(information).any() or np.any(information < 0.) or not 0. <= target <= 1.):
        raise ValueError('require a nonnegative divergence matrix per probe and an oracle fraction')
    probes = information.shape[-1]
    decisions = np.arange(worlds * policies).reshape(worlds, policies)
    charges = worlds * policies + np.arange(worlds * probes).reshape(worlds, probes)
    width = worlds * (policies + probes) + 1
    objective = np.zeros(width)
    objective[-1] = 1.

    limits, totals = [], []
    equal = []
    rows, allowed = alternatives.constraints(risk, conditional=True)
    allowed[-worlds:] -= target * alternatives.oracle_gain
    for world in range(worlds):
        subtotal = np.zeros(width)
        subtotal[decisions[world]] = 1.
        equal.append(subtotal)
        ledger = np.zeros(width)
        ledger[charges[world]], ledger[-1] = 1., -1.
        limits.append(ledger)
        totals.append(0.)
        for coefficients, bound in zip(rows[world::worlds], allowed[world::worlds], strict=True):
            constraint = np.zeros(width)
            constraint[decisions[world]] = coefficients
            limits.append(constraint)
            totals.append(bound)

    pairings = []
    for first, second in permutations(range(worlds), 2):
        evidence = information[first, second]
        if np.any(evidence > 0.) and np.isfinite(evidence).all():
            pairings.append((first, second))
        elif first < second and np.all(evidence == 0.):
            alias = np.zeros((policies, width))
            alias[:, decisions[first]] = np.eye(policies)
            alias[:, decisions[second]] = -np.eye(policies)
            equal.extend(alias)
    equality = np.asarray(equal)
    equal_total = np.r_[np.ones(worlds), np.zeros(len(equal) - worlds)]
    blocked = alternatives.excluded_releases(risk, conditional=common_support).any(axis=0)
    maximum = np.r_[np.tile(~blocked, worlds), np.full(worlds * probes + 1, CHARGE_LIMIT)]
    variable_limits = list(zip(np.zeros(width), maximum, strict=True))

    certified = 0.
    for _ in range(100):
        inequality, limit = np.asarray(limits), np.asarray(totals)
        fitted = linprog(objective, A_ub=inequality, b_ub=limit, A_eq=equality,
                         b_eq=equal_total, bounds=variable_limits, method='highs')
        if fitted.status == 2:
            return None
        if not fitted.success:
            raise ValueError(f'protected charge relaxation failed: {fitted.message}')
        dual = np.minimum(fitted.ineqlin.marginals, 0.)
        free = fitted.eqlin.marginals
        residual = objective - dual @ inequality - free @ equality
        # Correct numerical dual infeasibility with the bounds on the variables.
        certified = max(certified, float(dual @ limit + free @ equal_total + np.minimum(residual, 0.) @ maximum))
        chosen = fitted.x[decisions]
        for first, second in pairings:
            p, q = chosen[first], chosen[second]
            ratio = np.log(np.maximum(p, 1.e-12)) - np.log(np.maximum(q, 1.e-12))
            tilt = np.clip(ratio, -15., 15.)
            support = np.zeros(width)
            support[decisions[first]] = tilt
            support[decisions[second]] = -np.expm1(tilt)
            support[charges[first]] = -information[first, second]
            if support @ fitted.x > 1.e-6:
                limits.append(support)
                totals.append(0.)
        if len(limits) == len(inequality):
            break
    return certified


def examples():
    gain = np.array([[.5, 1.], [1., -1.], [1., -1.]])
    bank = Alternatives(gain, gain < 0, np.ones_like(gain), np.ones(3))
    yield 'one_candidate', bank, [[.5, .5], [.15, .5], [.5, .15]], [24., 24.]
    specialists = np.c_[np.zeros(3), np.ones((3, 3)) - 2 * np.eye(3)]
    exposure = np.c_[np.zeros(3), np.ones((3, 3))]
    separated = np.full((3, 3), .5) - .35 * np.eye(3)
    bank = Alternatives(specialists, specialists < 0, exposure, np.ones(3))
    yield 'different_failures', bank, separated, [16., 16., 16.]
    yield 'exact_alias', bank, np.full((3, 3), .5), [16., 16., 16.]
    gain = np.c_[np.full(3, .92), specialists[:, 1:]]
    bank = Alternatives(gain, gain < 0, np.ones_like(gain), np.ones(3))
    yield 'shared_adequate_policy', bank, separated, [16., 16., 16.]


def branching_cases():
    (task,) = (task for task in TASKS if task.reward == 'dense' and task.recovery == .35)
    retention = [[SOURCE_RETENTION[probe] - SHIFT_RADIUS * (probe == edit) for probe in CHANGED_ACTIONS]
                 for edit in CHANGED_ACTIONS]
    for horizon in (12, 24):
        bank = nondominated(single_shift_alternatives(task, horizon), RISK)
        yield horizon, bank, retention


def calculate():
    branching = ((f'branching_{horizon}_decisions', bank, retention, [1.] * len(CHANGED_ACTIONS))
                 for horizon, bank, retention in branching_cases())
    for name, decisions, observations, price in (*examples(), *branching):
        success = np.asarray(observations)
        common, _ = common_frontier(decisions)
        for target in (.8, .9):
            bound = charge_lower(decisions, success, price, target)
            pair_bounds = []
            for first, second in combinations(range(len(decisions.gain)), 2):
                index = [first, second]
                pair = Alternatives(decisions.gain[index], decisions.harm[index], decisions.exposure[index],
                                    decisions.oracle_gain[index])
                pair_bounds.append(charge_lower(pair, success[index], price, target))
            pair_lower = None if None in pair_bounds else max(pair_bounds)
            yield dict(fixture=name, target=target, no_evidence_gain=max(0., common), joint_lower=bound,
                       strongest_pair_lower=pair_lower, charge_limit=CHARGE_LIMIT)


def adaptive_frontiers():
    for horizon, bank, retention in branching_cases():
        probes = tuple(Probe(1, np.column_stack((p, 1. - p))) for p in np.asarray(retention).T)
        for budget in range(17):
            bound = solve(bank, probes, budget, RISK)
            yield dict(horizon=horizon, probes=budget, lower=bound.lower, upper=bound.upper,
                       decision_rules=bound.decision_rules)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output', type=Path, required=True)
    parser.add_argument('--adaptive-output', type=Path)
    args = parser.parse_args()
    write_csv(args.output, list(calculate()))
    if args.adaptive_output:
        write_csv(args.adaptive_output, list(adaptive_frontiers()))
