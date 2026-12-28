"""Evaluate pressure spacing with the same protected probe sequence in both arms."""

from functools import partial
from importlib import import_module
from statistics import mean
from types import SimpleNamespace
from unittest.mock import patch

from wide_transfer import clock_pressure_transfer_runner as inherited
from wide_transfer import matched_pressure_ordinals_development as spacing
from wide_transfer.panel import REGIMES


PAIRED, SPREAD = ARMS = tuple(spacing.ARMS)
NAMESPACE = 'held-out-pressure-spacing-common-probes'
SHARDS, ENGINEERING = 8, 2273999
DRAWS = tuple(range(2274000, 2275024))
HARM_CAP, LIFT_REQUIRED, PRESERVATION = .05, .05, -.05
EXPOSURE_TARGET, PRESSURE_MARGIN = 245, 1024
harness, comparator, metric = inherited.harness, inherited.comparator, inherited.metric


def compare(design, identity, namespace=NAMESPACE):
    paired, arms = None, {}
    for arm, batch in spacing.ARMS.items():
        with patch.object(inherited, 'BASE_RENEWAL', spacing.monitor(batch)):
            row, _ = inherited.run(design, identity, namespace, inherited.FULL)
        trace, = row.pop('arms').values()
        if paired is not None and row != paired:
            raise ValueError('matched probe schedules must share the world and assessment clocks')
        arms[arm], paired = trace, row
    return dict(paired, arms=arms)


def cell(design, rows, arm):
    with patch.multiple(metric, ARMS=ARMS, REFERENCE=PAIRED, COLD=PAIRED, WARM=PAIRED, PRIMARY=SPREAD):
        result = metric.cell(design, rows, arm)
    if result['family'] == design.REFUSAL:
        return result
    traces = [row['arms'][arm] for row in rows]
    added = [sum(check[5] for check in trace['sequence_renewals']) -
             sum(check[5] for check in row['arms'][PAIRED]['sequence_renewals'])
             for row, trace in zip(rows, traces, strict=True)]
    withdrawals = [inherited.timely(row, arm) for row in rows]
    result.update(operating_draws=sum(bool(trace['exposed']) for trace in traces),
                  pressure_charge_delta=mean(added), timed_withdrawals=sum(withdrawals),
                  timely_lift=metric.bounded_lower([int(timely) - int(inherited.timely(row, PAIRED))
                                                   for timely, row in zip(withdrawals, rows, strict=True)]))
    for phase in ('sampled', 'final', 'cumulative'):
        result[f'{phase}_lift'] = metric.lift(rows, arm, PAIRED, phase)
    return result


def verdict(design, cells):
    expected = {(family, law, arm) for family in design.FAMILIES for law in design.regimes(family) for arm in ARMS}
    if len(cells) != len(expected) or {(row['family'], row['law'], row['arm']) for row in cells} != expected:
        raise ValueError('provide every registered family, law, and arm exactly once')
    protected = [row for row in cells if row['family'] != design.REFUSAL]
    spread = [row for row in protected if row['arm'] == SPREAD]
    ordinary = [row for row in spread if row['law'] in REGIMES]
    adverse = [row for row in spread if row['law'] not in REGIMES]
    nominated = [row for row in ordinary if row['law'] == design.NOMINATIONS[row['family']]]
    if (len(ordinary), len(adverse), len(nominated)) != (20, 8, 4):
        raise ValueError('require four first assessments with five ordinary laws and two adverse laws each')
    faster = sorted({row['family'] for row in adverse if row['timely_lift'] >= LIFT_REQUIRED})
    underpowered = [dict(family=row['family'], law=row['law'], arm=row['arm'], exposed=row['operating_draws'])
                    for row in protected if 0 < row['operating_draws'] < EXPOSURE_TARGET]
    gates = dict(pressure_response=len(faster) >= 2,
                 pressure_budget=all(row['pressure_charge_delta'] <= PRESSURE_MARGIN for row in ordinary),
                 preservation=all(min(row[f'{phase}_lift'] for phase in ('sampled', 'final', 'cumulative')) >= PRESERVATION
                                  for row in ordinary),
                 harm=all(row['unconditional_upper'] <= HARM_CAP and (row['conditional_upper'] is None or
                          row['conditional_upper'] <= HARM_CAP) for row in protected),
                 exposed_precision=not underpowered,
                 adverse_withdrawal=all(row['adverse_active_upper'] <= HARM_CAP for row in adverse),
                 stationary_alarm=all(row['alarm_upper'] <= HARM_CAP for row in ordinary if row['law'] == 'stationary'),
                 scope=all(row['paid_losses'] == row['scope_failures'] == 0 for row in protected),
                 refusal=all(row['refused'] == row['draws'] and row['refusal_upper'] <= HARM_CAP
                             for row in cells if row['family'] == design.REFUSAL))
    pressure_qualified = all(gates.values())
    early = {target: sum(row[f'early_joint_{target}'] for row in nominated) for target in (80, 90)}
    late = {target: sum(row[f'sampled_joint_{target}'] and row[f'final_joint_{target}'] for row in ordinary)
            for target in (80, 90)}
    gates.update(early_joint_80=early[80] == len(nominated), late_joint_80=late[80] == len(ordinary))
    return dict(gates=gates, passed=all(gates.values()), pressure_qualified=pressure_qualified, faster=faster,
                low_exposure=underpowered, early_joint_80=early[80], early_joint_90=early[90],
                late_joint_80=late[80], late_joint_90=late[90])


def evaluate_case(design_name, identity):
    return compare(import_module(design_name), identity)


def registration(design):
    trial = SimpleNamespace(FAMILIES={name: SimpleNamespace(MEMORY_FAMILY=name) for name in design.FAMILIES},
                            ARMS=ARMS, matrix=design.matrix, case=partial(evaluate_case, design.__name__))
    return patch.multiple(harness, SHARDS=SHARDS, trial=trial, seal=design.lock, roster=design.roster,
                          cell=partial(cell, design), verdict=partial(verdict, design))
