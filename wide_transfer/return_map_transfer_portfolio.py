"""Compare activity-gated constant policies and return-supported observation maps."""

from statistics import mean
from unittest.mock import patch

from wide_transfer import checked_return_map_development as learner
from wide_transfer import variable_history_transfer_portfolio as previous
from wide_transfer.envelope_panel import REGIMES
from wide_transfer.public_cue_transfer_evaluation import lift


REFERENCE, SIMPLE, MATCHED, PRIMARY = 'frozen', 'simple', 'reset_control', 'return_map'
ARMS = REFERENCE, SIMPLE, MATCHED, PRIMARY
NAMESPACE = 'held-out-activity-gated-return-maps'
ARM_SETTINGS = dict(REFERENCE=REFERENCE, COLD=SIMPLE, WARM=MATCHED, PRIMARY=PRIMARY, ARMS=ARMS)
ROUTES = dict(learner.service.previous.ROUTES, recurring=learner.service.cadence.TAG,
              constant=learner.simple.TAG, return_map=learner.TAG)


def compare(design, identity, *, namespace=NAMESPACE):
    records, shared = {}, None
    for arm in ARMS:
        result, counters = learner.evaluate(design, identity, arm, namespace=namespace)
        trace, = result.pop('arms').values()
        if shared is not None and shared != result:
            raise ValueError('hold the simulator draw and evaluation clocks fixed across arms')
        if not trace.get('refused'):
            trace['return_map_evidence'] = counters
        records[arm], shared = trace, result
    return dict(shared, arms=records)


def cell(design, rows, arm):
    with patch.multiple(previous, ARMS=ARMS, ARM_SETTINGS=ARM_SETTINGS, ROUTES=ROUTES, EVENT=MATCHED):
        result = previous.cell(design, rows, arm)
    if result['family'] == design.REFUSAL:
        return result
    traces = [row['arms'][arm] for row in rows]
    result.update(
        activity_gate_draws=sum(trace['return_map_evidence']['activity_gates'] > 0 for trace in traces),
        map_fit_resets=sum(trace['return_map_evidence']['map_trials'] for trace in traces),
        mean_map_fit_charge=mean(trace['return_map_evidence']['map_charge'] for trace in traces),
        early_lift_vs_reset_control=lift(rows, arm, MATCHED, 'early'),
        final_lift_vs_reset_control=lift(rows, arm, MATCHED, 'final'),
        cumulative_lift_vs_reset_control=lift(rows, arm, MATCHED, 'cumulative'),
    )
    return result


def verdict(design, cells):
    expected = {(family, law, arm) for family in design.FAMILIES for law in design.regimes(family) for arm in ARMS}
    if len(cells) != len(expected) or {(row['family'], row['law'], row['arm']) for row in cells} != expected:
        raise ValueError('score every registered task, law and arm exactly once')
    primary = [row for row in cells if row['arm'] == PRIMARY and row['family'] != design.REFUSAL]
    ordinary = [row for row in primary if row['law'] in REGIMES]
    adverse = [row for row in primary if row['law'] not in REGIMES]
    nominated = [row for row in ordinary if row['law'] == design.NOMINATIONS[row['family']]]
    if (len(ordinary), len(adverse), len(nominated)) != (20, 8, 4):
        raise ValueError('require all ordinary laws and both adverse laws in four held-out families')
    transfers = sorted(row['family'] for row in nominated if row['return_map_final_active'] >= .25 * row['draws']
                       and min(row['sampled_lift_vs_event'], row['final_lift_vs_reset_control'],
                               row['cumulative_lift_vs_reset_control']) >= .05)
    early = sorted(row['family'] for row in nominated if row['early_lift_vs_reset_control'] >= .05
                   and row['return_map_early_repaired'] >= .25 * row['draws'])
    gates = dict(
        early_joint_80=all(row['early_joint_80'] for row in nominated),
        late_joint_80=all(row['sampled_joint_80'] and row['final_joint_80'] for row in ordinary),
        map_transfer=len(transfers) >= 2,
        early_map_repair=bool(early),
        preservation=all(min(row['sampled_lift'], row['final_lift'], row['cumulative_lift']) >= -.05 for row in ordinary),
        harm=all(row['unconditional_upper'] <= .05 and
                 (row['conditional_upper'] is None or row['conditional_upper'] <= .05) for row in primary),
        adverse_decline=all(row['adverse_active_upper'] <= .05 for row in adverse),
        stationary_alarm=all(row['alarm_upper'] <= .05 for row in ordinary if row['law'] == 'stationary'),
        scope=all(row['scope_failures'] == row['paid_losses'] == 0 for row in primary),
        refusal=all(row['refused'] == row['draws'] and row['refusal_upper'] <= .05
                    for row in cells if row['family'] == design.REFUSAL),
    )
    return dict(gates=gates, passed=all(gates.values()), transfer_families=transfers, early_map_families=early,
                early_joint_80=sum(row['early_joint_80'] for row in nominated),
                early_joint_90=sum(row['early_joint_90'] for row in nominated),
                late_joint_80=sum(row['sampled_joint_80'] and row['final_joint_80'] for row in ordinary),
                late_joint_90=sum(row['sampled_joint_90'] and row['final_joint_90'] for row in ordinary))
