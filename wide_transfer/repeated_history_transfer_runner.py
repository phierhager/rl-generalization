"""Freeze the external comparison of independent and repeated history assignments."""

from functools import partial
from importlib import import_module
from statistics import mean
from types import SimpleNamespace
from unittest.mock import patch

from wide_transfer import history_return_live_development as live
from wide_transfer import repeated_history_assignment_development as assignment
from wide_transfer.panel import REGIMES


CONTROL, STEP, REPEATED = ARMS = (live.INHERITED, *assignment.ARMS)
NAMESPACE = 'held-out-repeated-public-history-assignment'
DRAWS, ENGINEERING, SHARDS = tuple(range(2277000, 2278024)), 2276999, 8
HARM, LIFT, PRESERVATION = .05, .05, -.05
EXPOSURE_SHARE, CANDIDATE_FAMILIES = .25, 2
harness, metric = live.service.harness, live.service.metric


def compare(panel, identity, namespace=NAMESPACE):
    shared, traces = None, {}
    for arm in ARMS:
        mode = live.INHERITED if arm == CONTROL else live.HISTORY
        explore = assignment.Repeated if arm == REPEATED else None
        row, traces[arm] = live.collect(panel, identity, mode, namespace, exploration=explore)
        if shared is not None and row != shared:
            raise ValueError('match the inherited and assignment arms on the same worlds and clocks')
        shared = row
    return dict(shared, arms=traces)


def cell(panel, rows, arm):
    with patch.multiple(metric, ARMS=ARMS, REFERENCE=CONTROL, COLD=STEP, WARM=STEP, PRIMARY=REPEATED):
        result = metric.cell(panel, rows, arm)
    if result['family'] == panel.REFUSAL:
        return result
    traces = [row['arms'][arm] for row in rows]
    route = live.service.BASE_LEARNER.live.slot.routes.active_route
    result.update(
        history_screen_passes=sum(finding['stage'] == 'screen_passed' for trace in traces
                                  for finding in trace['history_return']),
        history_approvals=sum(trial['approval'] and trial['route'] == live.TAG for trace in traces
                              for trial in trace['trials']),
        history_final=sum(route(row, arm, 'final') == live.TAG for row in rows),
        history_early_repair=sum(any(trial['approval'] and trial['route'] == live.TAG
                                    and row['switch'] <= trial['start'] <= trial['finish'] <= row['clocks']['early']
                                    for trial in row['arms'][arm]['trials']) for row in rows),
        history_charge=mean(sum(finding['charge'] for finding in trace['history_return']) for trace in traces),
        timely_withdrawals=sum(live.service.timely(row, arm) for row in rows),
        operating_raw_histories=sum(trace['any_raw_loss'] for trace in traces),
    )
    for phase in ('early', 'sampled', 'final', 'cumulative'):
        result[f'{phase}_lift_vs_independent'] = metric.lift(rows, arm, STEP, phase)
    return result


def verdict(panel, cells):
    expected = {(name, law, arm) for name in panel.FAMILIES for law in panel.regimes(name) for arm in ARMS}
    if len(cells) != len(expected) or {(r['family'], r['law'], r['arm']) for r in cells} != expected:
        raise ValueError('require the complete held-out comparison matrix')
    protected = [row for row in cells if row['family'] != panel.REFUSAL]
    ordinary = [row for row in protected if row['arm'] == REPEATED and row['law'] in REGIMES]
    nominated = [row for row in ordinary if row['law'] == panel.NOMINATIONS[row['family']]]
    adverse = [row for row in protected if row['arm'] == REPEATED and row['law'] not in REGIMES]
    if (len(ordinary), len(adverse), len(nominated)) != (20, 8, 4):
        raise ValueError('require four first assessments with five ordinary and two adverse laws')
    qualified = [row['family'] for row in nominated if row['history_final'] >= EXPOSURE_SHARE * row['draws']
                 and min(row[f'{phase}_lift_vs_independent'] for phase in ('sampled', 'final', 'cumulative')) >= LIFT]
    late = {target: sum(row[f'sampled_joint_{target}'] and row[f'final_joint_{target}'] for row in ordinary)
            for target in (80, 90)}
    early = {target: sum(row[f'early_joint_{target}'] for row in nominated) for target in (80, 90)}
    precision = [dict(family=row['family'], law=row['law'], arm=row['arm'], draws=row['exposed'])
                 for row in protected if row['exposed'] and metric.live.upper_binomial(0, row['exposed'],
                                                                                      metric.live.TAIL) > HARM]
    gates = dict(
        proposal_transfer=len(qualified) >= CANDIDATE_FAMILIES,
        preservation=all(min(row[f'{phase}_lift'] for phase in ('sampled', 'final', 'cumulative')) >= PRESERVATION
                         for row in ordinary),
        harm=all(row['unconditional_upper'] <= HARM and (row['conditional_upper'] is None or
                 row['conditional_upper'] <= HARM) for row in protected),
        exposure_precision=not precision,
        adverse_withdrawal=all(row['adverse_active_upper'] <= HARM for row in adverse),
        stationary_alarm=all(row['alarm_upper'] <= HARM for row in ordinary if row['law'] == 'stationary'),
        scope=all(row['paid_losses'] == row['scope_failures'] == 0 for row in protected),
        refusal=all(row['refused'] == row['draws'] and row['refusal_upper'] <= HARM for row in cells
                    if row['family'] == panel.REFUSAL),
        early_joint_80=early[80] == len(nominated),
        late_joint_80=late[80] == len(ordinary),
    )
    return dict(gates=gates, passed=all(gates.values()), transferred=sorted(qualified), low_exposure=precision,
                early_joint_80=early[80], early_joint_90=early[90], late_joint_80=late[80], late_joint_90=late[90])


def evaluate_case(panel, identity):
    return compare(import_module(panel), identity)


def registration(panel):
    trial = SimpleNamespace(FAMILIES={name: SimpleNamespace(MEMORY_FAMILY=name) for name in panel.FAMILIES},
                            ARMS=ARMS, matrix=panel.matrix, case=partial(evaluate_case, panel.__name__))
    return patch.multiple(harness, SHARDS=SHARDS, trial=trial, seal=panel.lock, roster=panel.roster,
                          cell=partial(cell, panel), verdict=partial(verdict, panel))
