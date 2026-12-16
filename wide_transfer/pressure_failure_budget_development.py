"""Calculate pressure allocations that spend risk when service incurs a raw loss."""

import argparse
from math import isclose, prod
from pathlib import Path

import numpy as np

from confirmatory.study import write_csv
from wide_transfer import recurrent_service_panel
from wide_transfer.guarded_transfer import OPERATIONAL
from wide_transfer.lease_retention_panel import independent_contract
from wide_transfer.panel import FALLBACK
from wide_transfer.pressure_role_frontier import design_roles
from wide_transfer.recurrent_residual_development import PANELS
from wide_transfer.recurrent_service_online import PER_LEASE_RISK, SERVICE_RISK


FIRST_LOSS_LIMIT = .04
RECOVERY_LIMIT = 1. - (1. - SERVICE_RISK) / (1. - FIRST_LOSS_LIMIT)


def finite_bound(plan, schedule, requests):
    """Maximize harm over bounded hazards, allowing protected losses to advance the risk schedule."""
    probabilities = np.asarray(schedule, dtype=float)
    if (probabilities.ndim != 1 or not np.all((0. <= probabilities) & (probabilities <= 1.))
            or type(requests) is not int or requests < 0):
        raise ValueError('provide a sequence of operation probabilities and a finite request count')
    if not len(probabilities):
        return 0.
    operating = probabilities[:, None] * np.asarray(plan.ordinary)
    testing = (1. - probabilities[:, None]) * np.asarray(plan.protected)
    if plan.hazard_vertices is not None:
        vertices = np.asarray(plan.hazard_vertices)
        operating, testing = operating @ vertices.T, testing @ vertices.T
    values = np.zeros(len(probabilities) + 1)
    for _ in range(requests):
        prior = values[:-1]
        effect = (1.-prior[:, None]) * operating + (values[1:]-prior)[:, None] * testing
        if plan.hazard_vertices is None:
            extra = np.maximum(effect, 0.) @ np.asarray(plan.stratum_upper)
        else:
            extra = np.maximum(effect.max(axis=1), 0.)
        values = np.r_[prior + extra, 0.]
    return float(values[0])


def case(family, mechanism):
    catalogue = independent_contract(mechanism, (*mechanism.actions, FALLBACK)).catalogue
    ordinary = catalogue.mixtures[catalogue.names.index(catalogue.ordinary)]
    plan = design_roles(ordinary, catalogue.mixtures, catalogue.stratum_harm_upper)
    equal = min(OPERATIONAL, plan.operation_cap(PER_LEASE_RISK))
    one = min(OPERATIONAL, plan.operation_cap(SERVICE_RISK))
    first, later = (min(OPERATIONAL, plan.operation_cap(risk)) for risk in (FIRST_LOSS_LIMIT, RECOVERY_LIMIT))
    check = finite_bound(plan, (equal,) * 3, 380)
    if not isclose(plan.cumulative_bound(equal, 380, 3), check, rel_tol=0., abs_tol=1e-12):
        raise ValueError('a repeated probability must reproduce the original finite bound')
    rows = []
    for requests in (120, 380, 1200, 10000):
        for arm, schedule in (('three_equal', (equal,) * 3), ('stop_after_loss', (one,)), ('one_repair', (first, later))):
            raw_limit = 1. - prod(1. - plan.first_loss_bound(p) for p in schedule)
            finite = finite_bound(plan, schedule, requests)
            if finite > raw_limit + 1e-12 or raw_limit > SERVICE_RISK + 1e-12:
                raise ValueError('the finite harm bound must stay within the registered service ceiling')
            rows.append(dict(family=family, arm=arm, requests=requests, amplification=plan.amplification,
                             initial_operation=schedule[0], after_first_raw=schedule[1] if len(schedule) > 1 else 0.,
                             upper_harm=raw_limit, finite_harm=finite))
    return rows


def report(output):
    panels = (*PANELS, recurrent_service_panel)
    rows = [row for panel in panels for family, spec in panel.FAMILIES.items() if spec.qualified
            for row in case(family, panel.MECHANISMS[family])]
    write_csv(output, rows)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output', type=Path, required=True)
    report(parser.parse_args().output)
