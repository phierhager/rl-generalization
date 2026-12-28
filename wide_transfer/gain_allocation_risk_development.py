"""Independently assess raw harm on the candidates in the forced-fault replay."""

import argparse
from concurrent.futures import ProcessPoolExecutor
from csv import DictReader
from itertools import product
from pathlib import Path
from statistics import mean

from confirmatory.study import write_csv
from wide_transfer import feedback_role_panel as design
from wide_transfer.core import episode
from wide_transfer.decision_guard import EvidenceEpisodes
from wide_transfer.decision_switch_audit import changed_decision
from wide_transfer.envelope_learner import DeadlineController
from wide_transfer.feedback_role_guard import ARMS, guarded_policy
from wide_transfer.feedback_role_study import normalized_lease
from wide_transfer.gain_allocation import ARMS as ASSIGNMENT
from wide_transfer.protected_repair_quality_development import source_cases
from wide_transfer.stochastic_effects import lower_event
from wide_transfer.study import upper_binomial
from wide_transfer.transport_learner import CheckedTrials

RESETS = 1024
COHORT = 128
TAIL = .05 / (4 * COHORT)


def outcomes(record):
    family, draw, ticket = record
    world = design.Episodes(family, 'misdirected', 0, f'forced-audit-verification:{family}:{draw}')
    world.forced = False, True
    try:
        horizon, floor = world.interface.horizon, world.baseline
        b = DeadlineController(design.reference(world))
        reference, target = (guarded_policy(b, option, horizon) for option in (None, ticket))
        protected = CheckedTrials(EvidenceEpisodes(world, world.read_before_action))
        raw, exposed, harms, exposed_harms = [], 0, 0, 0
        for _ in range(RESETS):
            trial = episode(protected, world.spent + horizon + 1, target)
            if trial.returned < floor or world.blocked:
                raise ValueError('the independent stress recheck violated the protected floor')
            changed = changed_decision(trial, reference)
            harm = world.raw < floor
            exposed += changed
            harms += harm
            exposed_harms += changed and harm
            raw.append(world.raw)
        marginal = lower_event(harms, RESETS, TAIL), upper_binomial(harms, RESETS, TAIL)
        conditional = ((lower_event(exposed_harms, exposed, TAIL), upper_binomial(exposed_harms, exposed, TAIL))
                       if exposed else (0., 1.))
        label = 'above_limit' if max(marginal[0], conditional[0]) > .05 else (
            'within_limit' if max(marginal[1], conditional[1]) <= .05 else 'unresolved')
        return dict(family=family, draw=draw, raw=mean(raw), resets=RESETS, exposed=exposed, harms=harms,
                    exposed_harms=exposed_harms, marginal_lower=marginal[0], marginal_upper=marginal[1],
                    conditional_lower=conditional[0], conditional_upper=conditional[1], risk=label)
    finally:
        world.close()


def requests(source):
    for row in source_cases(source, 48):
        if row['regime'] != 'misdirected':
            continue
        repair = row['arms'][ARMS[1]]['repair']
        if repair is not None and repair['start'] >= row['switch'] and repair['scope_fit'] is not None:
            yield row['family'], row['draw'], normalized_lease(repair['scope_fit']['selected'])


def report(source, audit_log, output, workers):
    cases = list(requests(source))
    if len(cases) != COHORT:
        raise ValueError('the assessment did not preserve the forced audit cohort')
    with ProcessPoolExecutor(max_workers=workers) as pool:
        assessed = list(pool.map(outcomes, cases, chunksize=2))
    index = {(row['family'], str(row['draw'])): row for row in assessed}
    with audit_log.open() as handle:
        audits = [row for row in DictReader(handle) if row['law'] == 'misdirected']
    expected = {(*identity, arm) for identity, arm in product(index, ASSIGNMENT)}
    observed = {(row['family'], row['draw'], row['arm']) for row in audits}
    if observed != expected or len(observed) != len(audits):
        raise ValueError('the protected audit log does not match the independently reassessed roster')
    output.mkdir(parents=True, exist_ok=True)
    write_csv(output / 'rows.csv', assessed)
    combinations = sorted({(row['family'], row['arm']) for row in audits})
    summarized = []
    for family, arm in combinations:
        groups = [(row, index[(family, row['draw'])]) for row in audits if (row['family'], row['arm']) == (family, arm)]
        for risk in ('above_limit', 'within_limit', 'unresolved'):
            group = [row for row, assessment in groups if assessment['risk'] == risk]
            summarized.append(dict(family=family, arm=arm, assessment=risk, cases=len(group),
                                   certified=sum(row['approved'] == 'True' for row in group),
                                   rejected=sum(row['rejected'] == 'True' for row in group)))
    write_csv(output / 'cells.csv', summarized)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--source', type=Path, required=True)
    parser.add_argument('--audit-log', type=Path, required=True)
    parser.add_argument('--output', type=Path, required=True)
    parser.add_argument('--workers', type=int, default=2)
    report(**vars(parser.parse_args()))
