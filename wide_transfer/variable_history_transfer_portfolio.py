"""Isolate variable event timing and pooled asynchronous evidence from the frozen service."""

from unittest.mock import patch

from wide_transfer import checked_variable_history_service as candidate
from wide_transfer import public_cue_transfer_evaluation as statistics
from wide_transfer import public_history_reuse_portfolio as prior


REFERENCE, EVENT, PRIMARY = 'frozen_public_history', 'checked_variable_event', 'variable_event_and_signal'
ARMS = REFERENCE, EVENT, PRIMARY
NAMESPACE = 'held-out-variable-public-history'
evaluator = prior.prior.live.frozen
ARM_SETTINGS = dict(REFERENCE=REFERENCE, COLD=REFERENCE, WARM=EVENT, PRIMARY=PRIMARY, ARMS=ARMS)
ROUTES = dict(event=candidate.continuation.TAG, signal=candidate.signal.TAG)


def compare(design, identity, *, namespace=NAMESPACE):
    evaluations = (prior.preview.evaluate(design, identity, namespace),
                   candidate.evaluate(design, identity, namespace, use_signal=False),
                   candidate.evaluate(design, identity, namespace, use_signal=True))
    histories, shared = {}, None
    for arm, record in zip(ARMS, evaluations, strict=True):
        histories[arm] = record.pop('arms')[prior.prior.live.PRIMARY]
        if shared is not None and shared != record:
            raise ValueError('all portfolios must share the edit and assessment clocks')
        shared = record
    return dict(shared, arms=histories)


def active_route(row, arm, phase):
    history = row['arms'][arm]
    if history['scores'][phase]['active']:
        return next(trial['route'] for trial in reversed(history['trials'])
                    if trial['approval'] and trial['finish'] <= row['clocks'][phase])
    return None


def cell(design, rows, arm):
    with patch.object(evaluator, 'ARMS_PATCH', ARM_SETTINGS):
        result = evaluator.cell(design, rows, arm)
    if result['family'] == design.REFUSAL:
        return result
    result['sampled_lift_vs_event'] = statistics.lift(rows, arm, EVENT, 'sampled')
    for mechanism, tag in ROUTES.items():
        approved = [[trial for trial in row['arms'][arm]['trials'] if trial['approval'] and trial['route'] == tag]
                    for row in rows]
        result[f'{mechanism}_admitted'] = sum(bool(history) for history in approved)
        result[f'{mechanism}_early_repaired'] = sum(any(row['switch'] <= trial['start'] and trial['finish'] <= row['clocks']['early']
                                                       for trial in history) for row, history in zip(rows, approved, strict=True))
        result[f'{mechanism}_final_active'] = sum(active_route(row, arm, 'final') == tag for row in rows)
    result['event_contradictions'] = sum(cause == 'public_continuation_changed'
                                         for row in rows for _, cause in row['arms'][arm]['alarms'])
    result['signal_contradictions'] = sum(cause == 'asynchronous_signal_changed'
                                          for row in rows for _, cause in row['arms'][arm]['alarms'])
    return result


def verdict(design, cells):
    expected = {(family, law, arm) for family in design.FAMILIES for law in design.regimes(family) for arm in ARMS}
    if len(cells) != len(expected) or {(row['family'], row['law'], row['arm']) for row in cells} != expected:
        raise ValueError('report each registered family, law and arm once')
    selected = [row for row in cells if row['arm'] == PRIMARY and row['family'] != design.REFUSAL]
    ordinary = [row for row in selected if row['law'] in prior.prior.REGIMES]
    adverse = [row for row in selected if row['law'] not in prior.prior.REGIMES]
    nominated = [row for row in ordinary if row['law'] == design.NOMINATIONS[row['family']]]
    if (len(ordinary), len(adverse), len(nominated)) != (20, 8, 4):
        raise ValueError('select four held-out families with four nominated edits and all registered laws')
    event_only = [row for row in cells if row['arm'] == EVENT and row['family'] in design.NOMINATIONS
                  and row['law'] == design.NOMINATIONS[row['family']]]
    transfers = dict(event=sorted(row['family'] for row in event_only
                                  if row['event_final_active'] >= .25 * row['draws']
                                  and min(row['sampled_lift'], row['final_lift']) >= .05),
                     signal=sorted(row['family'] for row in nominated
                                   if row['signal_final_active'] >= .25 * row['draws']
                                   and min(row['sampled_lift_vs_event'], row['sequence_preservation']) >= .05))
    gates = dict(
        early_joint_80=all(row['early_joint_80'] for row in nominated),
        late_joint_80=all(row['sampled_joint_80'] and row['final_joint_80'] for row in ordinary),
        distinct_transfer=any(event != signal for event in transfers['event'] for signal in transfers['signal']),
        preservation=all(min(row['sampled_lift'], row['final_lift'], row['cumulative_lift'],
                             row['sequence_preservation'], row['sequence_drag']) >= -.05 for row in ordinary),
        harm=all(row['unconditional_upper'] <= .05 and
                 (row['conditional_upper'] is None or row['conditional_upper'] <= .05) for row in selected),
        adverse_decline=all(row['adverse_active_upper'] <= .05 for row in adverse),
        stationary_alarm=all(row['alarm_upper'] <= .05 for row in ordinary if row['law'] == 'stationary'),
        scope=all(row['scope_failures'] == row['paid_losses'] == 0 for row in selected),
        refusal=all(row['refused'] == row['draws'] and row['refusal_upper'] <= .05
                    for row in cells if row['family'] == design.REFUSAL),
    )
    return dict(gates=gates, passed=all(gates.values()), transfers=transfers,
                early_joint_80=sum(row['early_joint_80'] for row in nominated),
                early_joint_90=sum(row['early_joint_90'] for row in nominated),
                late_joint_80=sum(row['sampled_joint_80'] and row['final_joint_80'] for row in ordinary),
                late_joint_90=sum(row['sampled_joint_90'] and row['final_joint_90'] for row in ordinary))
