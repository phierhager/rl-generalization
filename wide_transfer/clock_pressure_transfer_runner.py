"""Compare clock-informed proposals and pressure timing with designated controls."""

from functools import partial
from importlib import import_module
from statistics import mean
from types import SimpleNamespace
from unittest.mock import patch

from wide_transfer import checked_factorized_live_development as clock
from wide_transfer import contextual_delay_transfer_runner as previous
from wide_transfer import staggered_pressure_clock_development as timing
from wide_transfer.panel import REGIMES


FULL, CHECKED_FULL, MATCHED, PRIMARY = ARMS = ('full_fit_paired_pressure', 'full_fit_spread_pressure',
                                                'matched_return_spread_pressure', 'clock_plan_spread_pressure')
SHARDS, DRAWS, ENGINEERING = 8, tuple(range(2271000, 2272024)), 2270999
NAMESPACE = 'held-out-clock-and-pressure-timing'
RECOVERY_LIMIT, EXPOSURE_TARGET, PRESSURE_MARGIN = 4096, 245, 1024
harness, comparator = previous.harness, previous.comparator
metric = comparator.statistic
recovery = previous.recovery
BASE_RENEWAL = recovery.renewal_type
BASE_LEARNER = previous.learner


def spread(frame, roles):
    parent = BASE_RENEWAL(frame, roles)

    class Renewal(timing.Staggered, parent):
        pass

    return Renewal


def run(design, identity, namespace, arm):
    factory = BASE_RENEWAL if arm == FULL else spread
    with patch.object(recovery, 'renewal_type', factory):
        if arm in (FULL, CHECKED_FULL):
            return previous.previous.proposals.run(design, identity, previous.FULL, namespace)
        stats = dict(factor_checks=0, factor_alignments=0, factor_accepts=0, factor_nominations=0)
        method = clock.REFERENCE if arm == MATCHED else clock.SHORT
        propose = partial(clock.learn, method=method, planning_stats=stats)
        with (patch.multiple(BASE_LEARNER, restore=clock.restore, learn=propose),
              recovery.checked_recovery(watch_commands=True, repair_frame=True, repair_commands=True)):
            result, trace = BASE_LEARNER.operate(design, identity, namespace, BASE_LEARNER.DIRECTIONAL)
        return result, dict(**trace, **stats)


def compare(design, identity, namespace=NAMESPACE):
    shared, arms = None, {}
    for arm in ARMS:
        header, stats = run(design, identity, namespace, arm)
        trace, = header.pop('arms').values()
        if shared is not None and header != shared:
            raise ValueError('pair pressure and clock comparisons on the same world and checkpoints')
        if not trace.get('refused'):
            trace['clock_pressure'] = stats
        shared, arms[arm] = header, trace
    return dict(shared, arms=arms)


def timely(row, arm):
    trace = row['arms'][arm]
    edited = row['switch']
    return not trace['any_raw_loss'] and any(
        edited <= at <= edited + RECOVERY_LIMIT for at, _ in trace['alarms'])


def cell(design, rows, arm):
    with patch.multiple(metric, ARMS=ARMS, REFERENCE=FULL, COLD=CHECKED_FULL, WARM=MATCHED, PRIMARY=PRIMARY):
        report = metric.cell(design, rows, arm)
    if report['family'] == design.REFUSAL:
        return report
    traces = [row['arms'][arm] for row in rows]
    charge = mean(sum(check[5] for check in entry['sequence_renewals']) for entry in traces)
    reference_charge = mean(sum(check[5] for check in row['arms'][FULL]['sequence_renewals']) for row in rows)
    route = BASE_LEARNER.live.slot.routes.active_route
    report.update(
        operating_draws=sum(bool(trace['exposed']) for trace in traces),
        timing_fit_draws=sum(bool(trace['clock_pressure'].get('factor_checks')) for trace in traces),
        timing_final_active=sum(
            bool(row['arms'][arm]['clock_pressure'].get('factor_checks'))
            and route(row, arm, 'final') == BASE_LEARNER.TAG for row in rows),
        pressure_charge_delta=charge-reference_charge,
        timed_withdrawals=sum(timely(row, arm) for row in rows),
        timely_lift=metric.bounded_lower([int(timely(row, arm))-int(timely(row, FULL)) for row in rows]))
    for phase in ('early', 'sampled', 'final', 'cumulative'):
        report[f'{phase}_lift_vs_spread_full'] = metric.lift(rows, arm, CHECKED_FULL, phase)
        report[f'{phase}_lift_vs_matched'] = metric.lift(rows, arm, MATCHED, phase)
    return report


def verdict(design, cells):
    normalized = [dict(row, pattern_final_active=row.get('timing_final_active', 0)) for row in cells]
    with patch.multiple(comparator, ARMS=ARMS, REFERENCE=FULL, SHORT=CHECKED_FULL, PRIMARY=PRIMARY):
        result = comparator.verdict(design, normalized)
    gates = result['gates']
    del gates['pattern_transfer'], gates['shortened_fit']
    ordinary = [row for row in cells if row['arm'] == PRIMARY and row['family'] in design.NOMINATIONS
                and row['law'] in REGIMES]
    adverse = [row for row in cells if row['family'] in design.NOMINATIONS and row['law'] not in REGIMES
               and row['arm'] == CHECKED_FULL]
    spread_ordinary = [row for row in cells if row['family'] in design.NOMINATIONS and row['law'] in REGIMES
                       and row['arm'] == CHECKED_FULL]
    scope = [row for row in cells if row['family'] in design.NOMINATIONS and row['arm'] in (CHECKED_FULL, PRIMARY)]
    supported = [row for row in ordinary if row['law'] == design.NOMINATIONS[row['family']]
                 and row['timing_final_active'] >= .25 * row['draws']
                 and min(row[f'{phase}_lift_vs_matched'] for phase in ('sampled', 'final', 'cumulative')) >= .05]
    withdrawal = sorted({row['family'] for row in adverse if row['timely_lift'] >= .05})
    unresolved = [dict(family=row['family'], law=row['law'], arm=row['arm'], exposed=row['operating_draws'])
                  for row in scope if 0 < row['operating_draws'] < EXPOSURE_TARGET]
    gates.update(clock_transfer=len(supported) >= 2, pressure_response=len(withdrawal) >= 2,
                 exposed_precision=not unresolved,
                 pressure_budget=all(row['pressure_charge_delta'] <= PRESSURE_MARGIN for row in spread_ordinary),
                 pressure_preservation=all(min(row[f'{phase}_lift'] for phase in ('sampled', 'final', 'cumulative')) >= -.05
                                           for row in spread_ordinary))
    gates['preservation'] &= all(min(row[f'{phase}_lift_vs_spread_full'] for phase in ('sampled', 'final', 'cumulative')) >= -.05
                                for row in ordinary)
    gates['harm'] &= all(row['unconditional_upper'] <= .05
                         and (row['conditional_upper'] is None or row['conditional_upper'] <= .05) for row in scope)
    gates['scope'] &= all(row['paid_losses'] == row['scope_failures'] == 0 for row in scope)
    return dict(result, transferred=sorted(row['family'] for row in supported), faster=withdrawal, low_exposure=unresolved,
                passed=all(gates.values()))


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
