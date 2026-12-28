"""Assess protected excitation and matched-budget return designs on a sealed roster."""

from functools import partial
from importlib import import_module
from statistics import mean
from types import SimpleNamespace
from unittest.mock import patch

from wide_transfer import protected_delay_admission_development as proposals
from wide_transfer import structural_reply_recovery_runner as previous


REFERENCE, UNIFORM, DIRECTIONAL, PRIMARY = ARMS = (proposals.REFERENCE, proposals.SHORT_UNIFORM,
                                                  proposals.SHORT_DIRECTIONAL, proposals.ACTIVE)
SHARDS, DRAWS, ENGINEERING = 8, tuple(range(2266000, 2266512)), 2265999
NAMESPACE = 'held-out-protected-excitation'
harness, comparator = previous.harness, previous.comparator


def compare(design, identity, namespace=NAMESPACE):
    shared, outcomes = None, {}
    for arm in ARMS:
        result, counters = proposals.run(design, identity, arm, namespace)
        trace, = result.pop('arms').values()
        if shared is not None and result != shared:
            raise ValueError('compare frozen proposals on the same task, law and clocks')
        if not trace.get('refused'):
            trace['protected_excitation'] = counters
        outcomes[arm], shared = trace, result
    return dict(shared, arms=outcomes)


def cell(design, rows, arm):
    metric = comparator.statistic
    with patch.multiple(metric, ARMS=ARMS, REFERENCE=REFERENCE, COLD=UNIFORM, WARM=DIRECTIONAL, PRIMARY=PRIMARY):
        report = metric.cell(design, rows, arm)
    if report['family'] == design.REFUSAL:
        return report
    evidence = [row['arms'][arm]['protected_excitation'] for row in rows]
    routes = proposals.live.slot.routes
    report.update(scout_used_draws=sum(bool(item['scouts']) for item in evidence),
                  scout_supported_draws=sum(bool(item['supported']) for item in evidence),
                  delay_checked_draws=sum(bool(item['delay_checks']) for item in evidence),
                  delay_nominated_draws=sum(bool(item['nominations']) for item in evidence),
                  delay_final_active=sum(routes.active_route(row, arm, 'final') == proposals.live.TAG for row in rows),
                  delay_fitting_charge=mean(item['charge'] + item['scout_charge'] for item in evidence))
    for phase in ('early', 'sampled', 'final', 'cumulative'):
        report[f'{phase}_lift_vs_short_uniform'] = metric.lift(rows, arm, UNIFORM, phase)
        report[f'{phase}_lift_vs_full_fit'] = metric.lift(rows, arm, PRIMARY, phase)
    return report


def verdict(design, cells):
    normalized = [dict(row, pattern_final_active=row.get('delay_final_active', 0)) for row in cells]
    with patch.multiple(comparator, ARMS=ARMS, REFERENCE=REFERENCE, SHORT=DIRECTIONAL, PRIMARY=PRIMARY):
        result = comparator.verdict(design, normalized)
    gates = result['gates']
    gates['excitation_transfer'] = gates.pop('pattern_transfer')
    gates['earlier_directed_recovery'] = gates.pop('shortened_fit')
    selected = [row for row in cells if row['arm'] == DIRECTIONAL
                and design.NOMINATIONS.get(row['family']) == row['law']]
    improved = sorted(row['family'] for row in selected if row['delay_final_active'] >= .25 * row['draws']
                      and min(row['sampled_lift_vs_short_uniform'], row['final_lift_vs_short_uniform']) >= .05)
    gates['matched_budget_return_gain'] = len(improved) >= 2
    return dict(result, passed=all(gates.values()), directed_gain=improved)


def evaluate_case(design_name, identity):
    return compare(import_module(design_name), identity)


def registration(design):
    trial = SimpleNamespace(FAMILIES={name: SimpleNamespace(MEMORY_FAMILY=name) for name in design.FAMILIES},
                            ARMS=ARMS, matrix=design.matrix, case=partial(evaluate_case, design.__name__))
    return patch.multiple(harness, SHARDS=SHARDS, trial=trial, seal=design.lock, roster=design.roster,
                          cell=partial(cell, design), verdict=partial(verdict, design))


if __name__ == '__main__':
    with patch.multiple(comparator, registration=registration, __doc__=__doc__):
        comparator.main()
