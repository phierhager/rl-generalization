"""Measure whether checked contextual replies transfer within a complete-program portfolio."""

from functools import partial
from importlib import import_module
from statistics import mean
from types import SimpleNamespace
from unittest.mock import patch

from wide_transfer import complete_and_contextual_portfolio as live
from wide_transfer import joint_reply_transfer_runner as previous


REFERENCE, PRIMARY, ARCHIVE = ARMS = live.ARMS
SHARDS, DRAWS, ENGINEERING = 8, tuple(range(2254000, 2254512)), 2253999
NAMESPACE = 'held-out-contextual-replies-and-complete-programs'
harness = previous.harness


def compare(design, identity, namespace=NAMESPACE):
    common, arms = None, {}
    for arm in ARMS:
        result = live.run(design, identity, arm, namespace)
        arms[arm], = result.pop('arms').values()
        if common is not None and result != common:
            raise ValueError('every proposal path must share the registered world and clocks')
        common = result
    return dict(common, arms=arms)


def cell(design, rows, arm):
    metric = previous.statistic
    with patch.multiple(metric, ARMS=ARMS, REFERENCE=REFERENCE, COLD=ARCHIVE, WARM=PRIMARY, PRIMARY=PRIMARY):
        result = metric.cell(design, rows, arm)
    if result['family'] == design.REFUSAL:
        return result
    reports = [row['arms'][arm]['separated_contextual_replies'] for row in rows]
    event_reports = [row['arms'][arm]['paired_event_programs'] for row in rows]
    result.update(contextual_survey_draws=sum(bool(r['acquisitions']) for r in reports),
                  contextual_nomination_draws=sum(bool(r['nominations']) for r in reports),
                  contextual_rebound_draws=sum(bool(r.get('rebound_nominations')) for r in reports),
                  contextual_charge=mean(r['charge'] for r in reports),
                  contextual_final_active=sum(live.slot.routes.active_route(row, arm, 'final') == live.contextual.TAG for row in rows),
                  paired_event_timing_draws=sum(bool(r['paired_timing']) for r in event_reports),
                  paired_event_nomination_draws=sum(bool(r['paired_nominations']) for r in event_reports),
                  paired_event_charge=mean(r['paired_event_charge'] for r in event_reports),
                  paired_event_final_active=sum(live.slot.routes.active_route(row, arm, 'final') == live.events.TAG for row in rows))
    for measure in ('early', 'sampled', 'final', 'cumulative'):
        result[f'{measure}_lift_vs_full_fit'] = metric.lift(rows, arm, PRIMARY, measure)
    return result


def verdict(design, cells):
    renamed = [dict(c, pattern_final_active=c.get('contextual_final_active', 0) + c.get('paired_event_final_active', 0))
               for c in cells]
    with patch.multiple(previous, ARMS=ARMS, REFERENCE=REFERENCE, SHORT=ARCHIVE, PRIMARY=PRIMARY):
        summary = previous.verdict(design, renamed)
    gates = summary['gates']
    gates['new_route_transfer'] = gates.pop('pattern_transfer')
    gates['archive_repair'] = gates.pop('shortened_fit')
    return summary


def evaluate_case(design_name, identity):
    return compare(import_module(design_name), identity)


def registration(design):
    trial = SimpleNamespace(FAMILIES={name: SimpleNamespace(MEMORY_FAMILY=name) for name in design.FAMILIES},
                            ARMS=ARMS, matrix=design.matrix, case=partial(evaluate_case, design.__name__))
    return patch.multiple(harness, SHARDS=SHARDS, trial=trial, seal=design.lock, roster=design.roster,
                          cell=partial(cell, design), verdict=partial(verdict, design))


if __name__ == '__main__':
    with patch.multiple(previous, registration=registration, __doc__=__doc__):
        previous.main()
