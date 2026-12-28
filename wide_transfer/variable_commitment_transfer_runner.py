"""Evaluate variable commitment counts and checked archive repair on unfamiliar tasks."""

from functools import partial
from importlib import import_module
from statistics import mean
from types import SimpleNamespace
from unittest.mock import patch

from wide_transfer import completed_window_transfer_runner as previous
from wide_transfer import variable_length_program_service_development as live


REFERENCE, FRESH, PRIMARY = ARMS = live.REFERENCE, live.ADAPTIVE, live.REBIND
SHARDS, DRAWS, ENGINEERING = 8, tuple(range(2262000, 2262512)), 2261999
NAMESPACE = 'held-out-variable-commitment-counts'
harness, comparator = previous.harness, previous.comparator


def compare(design, identity, namespace=NAMESPACE):
    shared, arms = None, {}
    for arm in ARMS:
        record, counters = live.run(design, identity, arm, namespace, after_windows=True)
        trace, = record.pop('arms').values()
        if shared is not None and record != shared:
            raise ValueError('use identical worlds and clocks while comparing variable commitment policies')
        if not trace.get('refused'):
            trace['variable_commitments'] = counters
        arms[arm], shared = trace, record
    return dict(shared, arms=arms)


def cell(design, rows, arm):
    metric = comparator.statistic
    with patch.multiple(metric, ARMS=ARMS, REFERENCE=REFERENCE, COLD=FRESH, WARM=FRESH, PRIMARY=PRIMARY):
        result = metric.cell(design, rows, arm)
    if result['family'] == design.REFUSAL:
        return result
    counters = [row['arms'][arm]['variable_commitments'] for row in rows]
    result.update(variable_recognized_draws=sum(bool(item['variable_signature']) for item in counters),
                  variable_nomination_draws=sum(bool(item['nominations']) for item in counters),
                  variable_rebind_draws=sum(bool(item.get('rebinds')) for item in counters),
                  variable_charge=mean(item['charge'] for item in counters),
                  variable_final_active=sum(live.slot.routes.active_route(row, arm, 'final') == live.TAG for row in rows))
    for phase in ('early', 'sampled', 'final', 'cumulative'):
        result[f'{phase}_lift_vs_full_fit'] = metric.lift(rows, arm, FRESH, phase)
    return result


def verdict(design, cells):
    prepared = [dict(cell, pattern_final_active=cell.get('variable_final_active', 0)) for cell in cells]
    with patch.multiple(comparator, ARMS=ARMS, REFERENCE=REFERENCE, SHORT=FRESH, PRIMARY=PRIMARY):
        result = comparator.verdict(design, prepared)
    gates = result['gates']
    gates['variable_count_transfer'] = gates.pop('pattern_transfer')
    del gates['shortened_fit']
    nominated = [row for row in cells if row['arm'] == PRIMARY and row['family'] in design.NOMINATIONS
                 and row['law'] == design.NOMINATIONS[row['family']]]
    faster = sorted(row['family'] for row in nominated if row['variable_rebind_draws'] >= .25 * row['draws']
                    and row['early_lift_vs_full_fit'] >= .05
                    and min(row['sampled_lift_vs_full_fit'], row['final_lift_vs_full_fit']) >= -.05)
    gates['archive_repair'] = bool(faster)
    return dict(result, passed=all(gates.values()), faster=faster)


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
