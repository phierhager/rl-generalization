"""Score whether independent pressure checks and monitored repair transfer together."""

from unittest.mock import patch

from wide_transfer import checked_pressure_memory_service as learner
from wide_transfer import variable_history_transfer_portfolio as previous
from wide_transfer.envelope_panel import REGIMES
from wide_transfer.public_cue_transfer_evaluation import bounded_lower, lift


REFERENCE, PRESSURE, MEMORY, PRIMARY = learner.ARMS
ARMS = learner.ARMS
ARM_SETTINGS = dict(REFERENCE=REFERENCE, COLD=PRESSURE, WARM=MEMORY, PRIMARY=PRIMARY, ARMS=ARMS)
ROUTES = dict(learner.previous.ROUTES, recurring=learner.cadence.TAG)


def cell(design, rows, arm):
    with patch.multiple(previous, ARMS=ARMS, ARM_SETTINGS=ARM_SETTINGS, ROUTES=ROUTES, EVENT=PRESSURE):
        result = previous.cell(design, rows, arm)
    if result['family'] == design.REFUSAL:
        return result
    traces = [row['arms'][arm] for row in rows]
    result['circuit_alarms'] = sum(cause == 'command_pair_pressure_loss' for trace in traces
                                   for _, cause in trace['alarms'])
    result['circuit_early_withdrawals'] = sum(any(row['switch'] <= point <= row['clocks']['early'] and
                                                 cause == 'command_pair_pressure_loss' for point, cause in trace['alarms'])
                                              for row, trace in zip(rows, traces, strict=True))
    result['active_reduction_vs_frozen'] = bounded_lower([
        int(row['arms'][REFERENCE]['scores']['final']['active']) - int(trace['scores']['final']['active'])
        for row, trace in zip(rows, traces, strict=True)
    ])
    result['early_lift_vs_pressure'] = lift(rows, arm, PRESSURE, 'early')
    result['final_lift_vs_pressure'] = lift(rows, arm, PRESSURE, 'final')
    result['cumulative_lift_vs_pressure'] = lift(rows, arm, PRESSURE, 'cumulative')
    for key in traces[0]['monitor_handoff']:
        result[key] = sum(trace['monitor_handoff'][key] for trace in traces)
    result['handoff_draws'] = sum(bool(trace['monitor_handoff']['cadence_handoff'] or
                                       trace['monitor_handoff']['window_reassigned']) for trace in traces)
    return result


def verdict(design, cells):
    expected = {(family, law, arm) for family in design.FAMILIES for law in design.regimes(family) for arm in ARMS}
    if len(cells) != len(expected) or {(row['family'], row['law'], row['arm']) for row in cells} != expected:
        raise ValueError('report every registered policy arm, family, and law exactly once')
    controls = [row for row in cells if row['family'] == design.REFUSAL]
    primary = [row for row in cells if row['arm'] == PRIMARY and row['family'] != design.REFUSAL]
    ordinary = [row for row in primary if row['law'] in REGIMES]
    adverse = [row for row in primary if row['law'] not in REGIMES]
    nominated = [row for row in ordinary if row['law'] == design.NOMINATIONS[row['family']]]
    if (len(ordinary), len(adverse), len(nominated)) != (20, 8, 4):
        raise ValueError('require four held-out families with five ordinary and two adverse laws each')
    memory = sorted(row['family'] for row in nominated if row['window_final_active'] + row['recurring_final_active'] >=
                    .25 * row['draws'] and min(row['sampled_lift_vs_event'], row['final_lift_vs_pressure']) >= .05
                    and row['cumulative_lift_vs_pressure'] >= .05)
    faster = sorted(row['family'] for row in nominated if row['early_lift_vs_pressure'] >= .05 and
                    row['handoff_draws'] >= .25 * row['draws'])
    protected = sorted({row['family'] for row in adverse if row['active_reduction_vs_frozen'] >= .10 and
                        row['adverse_active_upper'] <= .05 and row['circuit_early_withdrawals'] > 0})
    gates = dict(
        early_joint_80=all(row['early_joint_80'] for row in nominated),
        late_joint_80=all(row['sampled_joint_80'] and row['final_joint_80'] for row in ordinary),
        memory_transfer=len(memory) >= 2,
        faster_repair=bool(faster),
        pressure_transfer=len(protected) >= 2,
        preservation=all(min(row['sampled_lift'], row['final_lift'], row['cumulative_lift'],
                             row['cumulative_lift_vs_pressure']) >= -.05 for row in ordinary),
        harm=all(row['unconditional_upper'] <= .05 and
                 (row['conditional_upper'] is None or row['conditional_upper'] <= .05) for row in primary),
        adverse_decline=all(row['adverse_active_upper'] <= .05 for row in adverse),
        stationary_alarm=all(row['alarm_upper'] <= .05 for row in ordinary if row['law'] == 'stationary'),
        scope=all(row['scope_failures'] == row['paid_losses'] == 0 for row in primary),
        refusal=all(row['refused'] == row['draws'] and row['refusal_upper'] <= .05 for row in controls),
    )
    return dict(gates=gates, passed=all(gates.values()), memory_families=memory, faster_repair_families=faster,
                pressure_families=protected, early_joint_80=sum(row['early_joint_80'] for row in nominated),
                early_joint_90=sum(row['early_joint_90'] for row in nominated),
                late_joint_80=sum(row['sampled_joint_80'] and row['final_joint_80'] for row in ordinary),
                late_joint_90=sum(row['sampled_joint_90'] and row['final_joint_90'] for row in ordinary))
