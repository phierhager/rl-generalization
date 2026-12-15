"""Evaluate verified context-dependent delay and return fitting on a new roster."""

from functools import partial
from importlib import import_module
from statistics import mean
from types import SimpleNamespace
from unittest.mock import patch

from wide_transfer import contextual_delay_live_development as learner
from wide_transfer import protected_excitation_transfer_runner as previous
from wide_transfer.panel import REGIMES
from wide_transfer.study import upper_binomial


GLOBAL, RANDOM = learner.ARMS
PRIMARY, FULL = learner.DIRECTIONAL, previous.PRIMARY
ARMS = GLOBAL, RANDOM, PRIMARY, FULL
SHARDS, DRAWS, ENGINEERING = 8, tuple(range(2268000, 2268512)), 2267999
NAMESPACE = 'held-out-context-dependent-delay'
harness, comparator = previous.harness, previous.comparator
recovery = previous.proposals.study.recovery


def compare(design, identity, namespace=NAMESPACE):
    shared, rows = None, {}
    for arm in ARMS:
        if arm == FULL:
            result, telemetry = previous.proposals.run(design, identity, arm, namespace)
        else:
            with recovery.checked_recovery(watch_commands=True, repair_frame=True, repair_commands=True):
                result, telemetry = learner.operate(design, identity, namespace, arm)
        trace, = result.pop('arms').values()
        if shared is not None and shared != result:
            raise ValueError('context-dependent proposals require matched worlds and edit clocks')
        if not trace.get('refused'):
            trace['contextual_delay'] = telemetry
        rows[arm], shared = trace, result
    return dict(shared, arms=rows)


def cell(design, rows, arm):
    metric = comparator.statistic
    with patch.multiple(metric, ARMS=ARMS, REFERENCE=GLOBAL, COLD=RANDOM, WARM=FULL, PRIMARY=PRIMARY):
        result = metric.cell(design, rows, arm)
    if result['family'] == design.REFUSAL:
        return result
    evidence = [row['arms'][arm]['contextual_delay'] for row in rows]
    nominated = sum(bool(item.get('context_nominations')) for item in evidence)
    route = learner.live.slot.routes.active_route
    result.update(context_checked_draws=sum(bool(item.get('checked_context')) for item in evidence),
                  context_nomination_draws=nominated,
                  context_nomination_upper=upper_binomial(nominated, len(rows), metric.GAIN_TAIL),
                  delay_final_active=sum(route(row, arm, 'final') in (learner.TAG, learner.live.TAG) for row in rows),
                  delay_interactions=mean(item['charge'] + item.get('scout_charge', 0) for item in evidence))
    for phase in ('early', 'sampled', 'final', 'cumulative'):
        result[f'{phase}_lift_vs_full_fit'] = metric.lift(rows, arm, FULL, phase)
        result[f'{phase}_lift_vs_context_random'] = metric.lift(rows, arm, RANDOM, phase)
    return result


def verdict(design, cells):
    normalized = [dict(row, pattern_final_active=row.get('delay_final_active', 0)) for row in cells]
    with patch.multiple(comparator, ARMS=ARMS, REFERENCE=GLOBAL, SHORT=RANDOM, PRIMARY=PRIMARY):
        result = comparator.verdict(design, normalized)
    gates = result['gates']
    del gates['pattern_transfer'], gates['shortened_fit']
    ordinary = [row for row in cells if row['arm'] == PRIMARY and row['family'] in design.NOMINATIONS
                and row['law'] in REGIMES]
    targets = [row for row in ordinary if row['law'] == design.NOMINATIONS[row['family']]]
    transported = sorted(row['family'] for row in targets
                         if row['context_nomination_draws'] >= .25 * row['draws']
                         and row['delay_final_active'] >= .25 * row['draws']
                         and min(row['sampled_lift'], row['final_lift'], row['cumulative_lift']) >= .05)
    directed = sorted(row['family'] for row in targets
                      if min(row['sampled_lift_vs_context_random'], row['final_lift_vs_context_random']) >= .05)
    no_context = [row for row in ordinary if row['family'] in design.NO_CONTEXT]
    if not no_context:
        raise ValueError('register a family whose variable lag is hidden from the learner')
    gates['preservation'] &= all(min(row[f'{phase}_lift_vs_full_fit'] for phase in ('sampled', 'final', 'cumulative')) >= -.05
                                for row in ordinary)
    gates.update(conditional_delay_transfer=len(transported) >= 2, directed_return_lift=len(directed) >= 2,
                 unsupported_context_abstention=all(row['context_nomination_upper'] <= .05 for row in no_context))
    return dict(result, transferred=transported, directed_gain=directed, passed=all(gates.values()))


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
