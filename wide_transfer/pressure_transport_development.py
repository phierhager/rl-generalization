"""Calculate cumulative exposure when protected and operational fault laws can differ."""

import argparse
from itertools import product
from math import ceil, log, log1p
from pathlib import Path
from random import Random

import numpy as np
from scipy.optimize import linprog
from scipy.stats import binom

from confirmatory.study import write_csv
from wide_transfer import recurrent_service_panel
from wide_transfer.guarded_transfer import OPERATIONAL
from wide_transfer.lease_retention_panel import independent_contract
from wide_transfer.panel import FALLBACK
from wide_transfer.pressure_failure_budget_development import finite_bound
from wide_transfer.pressure_role_frontier import design_roles
from wide_transfer.recurrent_screen_evaluation import INTERVALS
from wide_transfer.recurrent_residual_development import PANELS


RISK = .05
REQUESTS = (380, 760, 1520)
TRANSPORT = (1., .85, .60)
NEW_HAZARD = (0., .00001, .00003, .00010, .00030, .00100)
SHADOW_AUDITS = (1024, 4096, 16384, 65536, 131072)


def cumulative(plan, shares, requests, upper, transport, slack):
    """Maximize cumulative harm when a protected hazard can be as low as transport*h-slack."""
    ordinary, pressure = np.asarray(plan.ordinary), np.asarray(plan.protected)
    upper, transport, slack = (np.asarray(values, dtype=float) for values in (upper, transport, slack))
    shares = np.asarray(shares, dtype=float)
    if (plan.hazard_vertices is not None or any(values.shape != ordinary.shape for values in (upper, transport, slack))
            or any(not np.all((0. <= values) & (values <= 1.)) for values in (shares, upper, transport, slack))
            or type(requests) is not int or requests < 0 or shares.ndim != 1 or np.any(np.diff(shares) > 0.)):
        raise ValueError('independent stratum bounds require decreasing operational shares and finite request counts')
    if not len(shares):
        return 0.
    threshold = np.divide(slack, transport, out=np.ones_like(slack), where=transport > 0.)
    kink = np.minimum(threshold, upper)
    minimum_protected = np.maximum(transport*upper-slack, 0.)
    operation, probe = shares[:, None]*ordinary, (1.-shares[:, None])*pressure
    values = np.zeros(len(shares)+1)
    for _ in range(requests):
        future, repaired = values[:-1], values[1:]
        advantage = operation * (1.-future[:, None])
        withdrawal = probe * (future-repaired)[:, None]
        benefit = np.maximum(advantage*kink, advantage*upper-withdrawal*minimum_protected)
        values[:-1] += benefit.sum(axis=1)
    return float(values[0])


def independently_optimize(plan, shares, requests, upper, transport, slack):
    """Solve the same finite game using a linear program over both raw hazard laws."""
    size = len(upper)
    operation, probes = np.array(plan.ordinary), np.array(plan.protected)
    constraints = np.column_stack((np.diag(transport), -np.eye(size)))
    values = np.zeros(len(shares)+1)
    for _ in range(requests):
        improved = []
        for index, share in enumerate(shares):
            future = values[index]
            effect = np.r_[share*operation*(1.-future), (1.-share)*probes*(values[index+1]-future)]
            result = linprog(-effect, A_ub=constraints, b_ub=slack,
                             bounds=[(0., maximum) for maximum in upper] + [(0., 1.)]*size, method='highs',
                             options={'dual_feasibility_tolerance': 1e-10, 'primal_feasibility_tolerance': 1e-10})
            if not result.success:
                raise ValueError(result.message)
            improved.append(future-result.fun)
        values = np.r_[improved, 0.]
    return float(values[0])


def cap(plan, shares, requests, upper, transport, slack):
    if cumulative(plan, shares, requests, upper, transport, slack) <= RISK:
        return shares
    low, high = 0., 1.
    for _ in range(30):
        scale = (low+high)/2.
        chosen = tuple(scale*share for share in shares)
        if cumulative(plan, chosen, requests, upper, transport, slack) <= RISK:
            low = scale
        else:
            high = scale
    return tuple(low*share for share in shares)


def hidden_tolerance(plan, shares, requests, existing, transport):
    """Find the largest new undetectable stratum fault compatible with the lifetime target."""
    zeros = (0.,)*(len(existing)-1)
    low, high = 0., 1.
    for _ in range(40):
        fault = (low+high)/2.
        if cumulative(plan, shares, requests, (fault, *existing[1:]), transport, (fault, *zeros)) <= RISK:
            low = fault
        else:
            high = fault
    return low


def audit_power(count, bound, actual):
    """Approve only when a fresh matched shadow puts its exact upper bound below the tolerance."""
    low, high = -1, count
    while high-low > 1:
        threshold = (low+high)//2
        if binom.cdf(threshold, count, bound) <= .05:
            low = threshold
        else:
            high = threshold
    return low, float(binom.cdf(low, count, actual))


def audit_check(plan, base, shares):
    ones, zeros = (1.,)*len(base), (0.,)*len(base)
    exact = cumulative(plan, shares, 380, base, ones, zeros)
    if abs(exact-finite_bound(plan, shares, 380)) > 1e-12:
        raise ValueError('transport verified in every stratum must recover the original bound')
    seed = Random('pressure transport proof')
    for _ in range(8):
        upper = tuple(seed.random() for _ in base)
        transport = tuple(seed.random() for _ in base)
        slack = tuple(.04*seed.random() for _ in base)
        first, second = sorted((seed.random(), seed.random()), reverse=True)
        requests = seed.randrange(2, 12)
        quick = cumulative(plan, (first, second), requests, upper, transport, slack)
        exact = independently_optimize(plan, (first, second), requests, upper, transport, slack)
        if abs(quick-exact) > 1e-10:
            raise ValueError('the analytic support function must match the independent certificate')


def cases(family, mechanism):
    catalogue = independent_contract(mechanism, (*mechanism.actions, FALLBACK)).catalogue
    ordinary = catalogue.mixtures[catalogue.names.index(catalogue.ordinary)]
    base = catalogue.stratum_harm_upper
    plan = design_roles(ordinary, catalogue.mixtures, base)
    nominal = tuple(min(OPERATIONAL, plan.operation_cap(risk)) for risk in INTERVALS)
    audit_check(plan, base, nominal)
    zeros = (0.,)*(len(base)-1)
    for requests, strength in product(REQUESTS, TRANSPORT):
        factors = (1., *(strength for _ in base[1:]))
        tolerance = hidden_tolerance(plan, nominal, requests, base, factors)
        shadow = ceil(log(.05)/log1p(-tolerance)) if tolerance else None
        for novel in NEW_HAZARD:
            upper = (novel, *base[1:])
            violations = (novel, *zeros)
            risk = cumulative(plan, nominal, requests, upper, factors, violations)
            robust = cap(plan, nominal, requests, upper, factors, violations)
            robust_bound = cumulative(plan, robust, requests, upper, factors, violations)
            alone = cumulative(plan, nominal, requests, (novel, *zeros), factors, violations)
            exact_single = 1. - (1. - nominal[0]*ordinary[0]*novel)**requests
            if abs(alone-exact_single) > 1e-11 or robust_bound > RISK+1e-11:
                raise ValueError('a role-only fault must remain invisible until its first operational loss')
            yield dict(family=family, requests=requests, retained_pressure=strength, hidden_raw_risk=novel,
                       existing_first_share=nominal[0], existing_repair_share=nominal[1], existing_harm_upper=risk,
                       hidden_only_risk=alone, adjusted_first_share=robust[0], adjusted_repair_share=robust[1],
                       adjusted_harm_upper=robust_bound, hidden_tolerance=tolerance, zero_loss_shadow_trials=shadow)


def main(output, shadow_output):
    rows = [row for panel in (*PANELS, recurrent_service_panel)
            for family, mechanism in panel.MECHANISMS.items() if panel.FAMILIES[family].qualified
            for row in cases(family, mechanism)]
    write_csv(output, rows)
    powers = []
    for row in rows:
        if row['requests'] != 760 or row['retained_pressure'] != 1. or row['hidden_raw_risk'] not in (0., .00010):
            continue
        for samples in SHADOW_AUDITS:
            allowed, accept = audit_power(samples, row['hidden_tolerance'], row['hidden_raw_risk'])
            powers.append(dict(family=row['family'], requests=row['requests'], trials=samples, maximum_failures=allowed,
                               hidden_tolerance=row['hidden_tolerance'], hidden_raw_risk=row['hidden_raw_risk'], release_probability=accept))
    write_csv(shadow_output, powers)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output', required=True, type=Path)
    parser.add_argument('--shadow-output', required=True, type=Path)
    main(**vars(parser.parse_args()))
