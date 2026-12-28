"""Evaluate whether completed observation windows transfer through protected repair."""

from functools import partial
from importlib import import_module
from statistics import mean
from types import SimpleNamespace
from unittest.mock import patch

from wide_transfer import censored_portfolio_development as live
from wide_transfer import contextual_portfolio_transfer_runner as previous


REFERENCE, FRESH, PRIMARY = ARMS = live.ARMS
SHARDS, DRAWS, ENGINEERING = 8, tuple(range(2258000, 2258512)), 2257999
NAMESPACE = 'held-out-completed-observation-windows'
harness, comparator = previous.harness, previous.previous


def compare(design, identity, namespace=NAMESPACE):
    shared, arms = None, {}
    for arm in ARMS:
        record = live.run(design, identity, arm, namespace)
        arms[arm], = record.pop('arms').values()
        if shared is not None and record != shared:
            raise ValueError('every evidence route must share the external world and checkpoint clocks')
        shared = record
    return dict(shared, arms=arms)


def cell(design, rows, arm):
    metric = comparator.statistic
    with patch.multiple(metric, ARMS=ARMS, REFERENCE=REFERENCE, COLD=FRESH, WARM=FRESH, PRIMARY=PRIMARY):
        result = metric.cell(design, rows, arm)
    if result['family'] == design.REFUSAL:
        return result
    counts = [row['arms'][arm]['completed_window_replies'] for row in rows]
    result.update(window_source_draws=sum(bool(item['sources']) for item in counts),
                  window_nomination_draws=sum(bool(item['nominations']) for item in counts),
                  window_rebind_draws=sum(bool(item['rebound']) for item in counts),
                  window_charge=mean(item['charge'] + item['quick_charge'] for item in counts),
                  window_final_active=sum(live.timing.portfolio.slot.routes.active_route(row, arm, 'final') == live.timing.TAG
                                         for row in rows))
    for phase in ('early', 'sampled', 'final', 'cumulative'):
        result[f'{phase}_lift_vs_full_fit'] = metric.lift(rows, arm, FRESH, phase)
    return result


def verdict(design, cells):
    events = [dict(cell, pattern_final_active=cell.get('window_final_active', 0)) for cell in cells]
    with patch.multiple(comparator, ARMS=ARMS, REFERENCE=REFERENCE, SHORT=FRESH, PRIMARY=PRIMARY):
        result = comparator.verdict(design, events)
    gates = result['gates']
    gates['completed_window_transfer'] = gates.pop('pattern_transfer')
    del gates['shortened_fit']
    nominated = [row for row in cells if row['arm'] == PRIMARY and row['family'] in design.NOMINATIONS
                 and row['law'] == design.NOMINATIONS[row['family']]]
    faster = sorted(row['family'] for row in nominated if row['window_rebind_draws'] >= .25 * row['draws']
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
