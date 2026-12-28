"""Isolate command-specific discovery and coherent feedback on external histories."""

from unittest.mock import patch

from wide_transfer import checked_coherent_event_service as learner
from wide_transfer import variable_history_transfer_portfolio as previous


REFERENCE, RANKED, PRIMARY = 'frozen_variable_history', 'ranked_literal_continuation', 'ranked_coherent_feedback'
ARMS = REFERENCE, RANKED, PRIMARY
ARM_SETTINGS = dict(REFERENCE=REFERENCE, COLD=REFERENCE, WARM=RANKED, PRIMARY=PRIMARY, ARMS=ARMS)
ROUTES = dict(event=learner.prior.continuation.TAG, coherent=learner.TAG, signal=learner.prior.signal.TAG)
NAMESPACE = 'held-out-coherent-event-feedback'


def compare(design, identity, *, namespace=NAMESPACE):
    evaluations = (learner.prior.evaluate(design, identity, namespace, use_signal=True),
                   learner.evaluate(design, identity, namespace, coherent=False),
                   learner.evaluate(design, identity, namespace, coherent=True))
    outcomes, header = {}, None
    for arm, row in zip(ARMS, evaluations, strict=True):
        outcome, = row.pop('arms').values()
        if header is not None and header != row:
            raise ValueError('hold environment draws and assessment clocks fixed across comparisons')
        outcomes[arm], header = outcome, row
    return dict(header, arms=outcomes)


def cell(design, rows, arm):
    with patch.multiple(previous, ARMS=ARMS, ARM_SETTINGS=ARM_SETTINGS, ROUTES=ROUTES, EVENT=RANKED):
        return previous.cell(design, rows, arm)


def verdict(design, cells):
    expected = {(family, law, arm) for family in design.FAMILIES for law in design.regimes(family) for arm in ARMS}
    if len(cells) != len(expected) or {(row['family'], row['law'], row['arm']) for row in cells} != expected:
        raise ValueError('provide each registered external condition and arm exactly once')
    chosen = [row for row in cells if row['arm'] == PRIMARY and row['family'] != design.REFUSAL]
    ordinary = [row for row in chosen if row['law'] in previous.prior.prior.REGIMES]
    adverse = [row for row in chosen if row['law'] not in previous.prior.prior.REGIMES]
    nominated = [row for row in ordinary if row['law'] == design.NOMINATIONS[row['family']]]
    if (len(ordinary), len(adverse), len(nominated)) != (20, 8, 4):
        raise ValueError('require four independent families with five ordinary and two adverse laws')
    successful = [row['family'] for row in nominated if row['coherent_final_active'] >= .25 * row['draws']
                  and min(row['sampled_lift_vs_event'], row['sequence_preservation']) >= .05]
    evidence = [row['family'] for row in cells if row['arm'] == RANKED and row['family'] in design.NOMINATIONS
                and row['law'] == design.NOMINATIONS[row['family']]
                and row['event_final_active'] >= .25 * row['draws']
                and min(row['sampled_lift'], row['final_lift']) >= .05]
    gates = dict(
        early_joint_80=all(row['early_joint_80'] for row in nominated),
        late_joint_80=all(row['sampled_joint_80'] and row['final_joint_80'] for row in ordinary),
        coherent_transfer=len(successful) >= 2,
        preservation=all(min(row['sampled_lift'], row['final_lift'], row['cumulative_lift'],
                             row['sequence_preservation'], row['sequence_drag']) >= -.05 for row in ordinary),
        harm=all(row['unconditional_upper'] <= .05 and
                 (row['conditional_upper'] is None or row['conditional_upper'] <= .05) for row in chosen),
        adverse_decline=all(row['adverse_active_upper'] <= .05 for row in adverse),
        stationary_alarm=all(row['alarm_upper'] <= .05 for row in ordinary if row['law'] == 'stationary'),
        scope=all(row['scope_failures'] == row['paid_losses'] == 0 for row in chosen),
        refusal=all(row['refused'] == row['draws'] and row['refusal_upper'] <= .05
                    for row in cells if row['family'] == design.REFUSAL),
    )
    return dict(gates=gates, passed=all(gates.values()), coherent_families=sorted(successful),
                ranked_event_families=sorted(evidence),
                early_joint_80=sum(row['early_joint_80'] for row in nominated),
                early_joint_90=sum(row['early_joint_90'] for row in nominated),
                late_joint_80=sum(row['sampled_joint_80'] and row['final_joint_80'] for row in ordinary),
                late_joint_90=sum(row['sampled_joint_90'] and row['final_joint_90'] for row in ordinary))
