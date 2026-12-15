"""Compare how fitted public histories support continuations and live recertification."""

from unittest.mock import patch

from wide_transfer import checked_preview_replay_service as preview
from wide_transfer import delayed_joint_reply_portfolio as prior


REFERENCE, REPLIES, PRIMARY = 'frozen_delayed_portfolio', 'spaced_reply_service', 'public_history_reuse'
ARMS = REFERENCE, REPLIES, PRIMARY
NAMESPACE = 'external-public-history-reuse'


def spaced(design, identity, namespace):
    service = preview.delayed

    def fit(*args):
        return service.fit(*args, reuse=True)

    with (patch.multiple(prior.replies, restore=service.restore, restore_local=service.restore_local,
                         admitted=service.admitted, Renewal=service.Renewal),
          patch.object(prior, 'fit_joint_reply', fit)):
        return prior.case(design, identity, delayed_motion=True, joint_replies=True, namespace=namespace)


def compare(design, identity, *, namespace=NAMESPACE):
    earlier = prior.case(design, identity, delayed_motion=True, joint_replies=True, namespace=namespace)
    reply_only = spaced(design, identity, namespace)
    combined = preview.evaluate(design, identity, namespace)
    choices = {}
    for arm, result in zip(ARMS, (earlier, reply_only, combined), strict=True):
        choices[arm] = result.pop('arms')[prior.live.PRIMARY]
    if earlier != reply_only or earlier != combined:
        raise ValueError('the three portfolios must share the edit and assessment clocks')
    return dict(earlier, arms=choices)


def cell(design, rows, arm):
    evaluator = prior.live.frozen
    arms = dict(REFERENCE=REFERENCE, COLD=REFERENCE, WARM=REPLIES, PRIMARY=PRIMARY, ARMS=ARMS)
    with patch.object(evaluator, 'ARMS_PATCH', arms):
        result = evaluator.cell(design, rows, arm)
    if result['family'] == design.REFUSAL:
        return result
    for name, tag in (('preview', preview.TAG), ('spaced', preview.delayed.TAG)):
        result[f'{name}_admitted'] = sum(any(attempt['approval'] and attempt['route'] == tag
                                             for attempt in row['arms'][arm]['trials']) for row in rows)
        active_count = 0
        for row in rows:
            outcome = row['arms'][arm]
            if outcome['scores']['final']['active']:
                incumbent = next(attempt for attempt in reversed(outcome['trials'])
                                 if attempt['approval'] and attempt['finish'] <= row['clocks']['final'])
                active_count += incumbent['route'] == tag
        result[f'{name}_final_active'] = active_count
    return result


def verdict(design, cells):
    expected = {(family, law, arm) for family in design.FAMILIES for law in design.regimes(family) for arm in ARMS}
    if len(cells) != len(expected) or {(row['family'], row['law'], row['arm']) for row in cells} != expected:
        raise ValueError('require all registered families, laws and comparison arms')
    selected = [row for row in cells if row['arm'] == PRIMARY and row['family'] != design.REFUSAL]
    ordinary = [row for row in selected if row['law'] in prior.REGIMES]
    adverse = [row for row in selected if row['law'] not in prior.REGIMES]
    nominated = [row for row in ordinary if design.NOMINATIONS[row['family']] == row['law']]
    if (len(ordinary), len(adverse), len(nominated)) != (20, 8, 4):
        raise ValueError('require four nominated edits and each ordinary and adverse law')
    lifted = [row for row in nominated if min(row['sampled_lift'], row['final_lift']) >= .05]
    transfers = {name: sorted(row['family'] for row in lifted if row[f'{name}_final_active'] >= .25*row['draws'])
                 for name in ('preview', 'spaced')}
    gates = dict(
        early_joint_80=all(row['early_joint_80'] for row in nominated),
        late_joint_80=all(row['sampled_joint_80'] and row['final_joint_80'] for row in ordinary),
        distinct_transfer=any(left != right for left in transfers['preview'] for right in transfers['spaced']),
        preservation=all(min(row['sampled_lift'], row['final_lift'], row['cumulative_lift'],
                             row['sequence_preservation'], row['sequence_drag']) >= -.05 for row in ordinary),
        harm=all(row['unconditional_upper'] <= .05 and
                 (row['conditional_upper'] is None or row['conditional_upper'] <= .05) for row in selected),
        adverse_decline=all(row['adverse_active_upper'] <= .05 for row in adverse),
        stationary_alarm=all(row['alarm_upper'] <= .05 for row in ordinary if row['law'] == 'stationary'),
        scope=all(row['paid_losses'] == row['scope_failures'] == 0 for row in selected),
        refusal=all(row['refused'] == row['draws'] and row['refusal_upper'] <= .05
                    for row in cells if row['family'] == design.REFUSAL),
    )
    return dict(gates=gates, passed=all(gates.values()), transfers=transfers,
                early_joint_80=sum(row['early_joint_80'] for row in nominated),
                early_joint_90=sum(row['early_joint_90'] for row in nominated),
                late_joint_80=sum(row['sampled_joint_80'] and row['final_joint_80'] for row in ordinary),
                late_joint_90=sum(row['sampled_joint_90'] and row['final_joint_90'] for row in ordinary))
