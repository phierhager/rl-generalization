"""Run the checked delayed-motion and joint-reply routes in one protected service."""

from contextlib import contextmanager, nullcontext
from functools import partial
from unittest.mock import patch

from wide_transfer import clock_context_motion as coded
from wide_transfer import clock_context_motion_service as motion
from wide_transfer import delayed_motion_live_service as delayed
from wide_transfer import evidence_selected_qualification as safety
from wide_transfer.envelope_panel import REGIMES
from wide_transfer import public_joint_reply_live_service as replies
from wide_transfer import randomized_motion_live_study as live


BASE_COLLECT, BASE_SUMMARY = live.frozen.collect, live.frozen.summarize
REFERENCE, MOTION, REPLIES, PRIMARY = 'pulse_witness_live', 'delayed_motion', 'joint_replies', 'delayed_motion_and_replies'
ARMS = REFERENCE, MOTION, REPLIES, PRIMARY
ARMS_PATCH = dict(REFERENCE=REFERENCE, COLD=MOTION, WARM=REPLIES, PRIMARY=PRIMARY, ARMS=ARMS)


def nominate(world, reference, capability, cutoff, seed):
    rules, proof = delayed.nominate(world, reference, capability, cutoff, seed)
    return {coded.CONDITIONED: rules}, proof


def fit_joint_reply(self, world, reference, capability, deadline, seed, floor, score):
    return replies.fit(self, world, reference, capability, deadline, seed, floor, score, quick=True)


@contextmanager
def portfolio(*, delayed_motion, joint_replies):
    """Keep the shared rollout, admission, and pressure rules for either proposal route."""
    motion_hooks, model_hooks = {}, {}
    if delayed_motion:
        motion_hooks['run'] = partial(delayed.run, reuse=True)
        model_hooks.update(nominate=nominate, restore=delayed.restore)
    if joint_replies:
        motion_hooks.update(fit=fit_joint_reply, admitted=replies.admitted,
                            Renewal=replies.Renewal, restore=replies.restore, restore_local=replies.restore_local)
    with (patch.multiple(motion, **motion_hooks) if motion_hooks else nullcontext(),
          patch.multiple(coded, **model_hooks) if model_hooks else nullcontext()):
        yield


def collect_delayed(design, family, law, switch, seed, _arm, *, fragment_transformations):
    return BASE_COLLECT(design, family, law, switch, seed, live.frozen.PRIMARY,
                        fragment_transformations=fragment_transformations)


def summarize(design, family, law, seed, history, switch, clocks, width):
    result = BASE_SUMMARY(design, family, law, seed, history, switch, clocks, width)
    for trial, attempt in zip(result['trials'], history['attempts'], strict=True):
        fitted = attempt['fitted']
        trial.update(joint_reply=fitted.get('joint_reply'), joint_reply_reused=fitted.get('joint_reply_reused'),
                     joint_reply_expanded=fitted.get('joint_reply_expanded'))
        if trial['approval'] and fitted.get('joint_reply_reused'):
            trial['reused'] = True
    return result


def case(panel, identity, *, delayed_motion, joint_replies, namespace):
    """Replay a comparison arm through the unchanged scorer and its assessment clocks."""
    arm = live.PRIMARY
    slots = dict.fromkeys(('REFERENCE', 'COLD', 'WARM', 'PRIMARY'), arm)
    collect = collect_delayed if delayed_motion else live.collect_for(arm)
    with (portfolio(delayed_motion=delayed_motion, joint_replies=joint_replies),
          patch.multiple(live.frozen, ARMS_PATCH=dict(slots, ARMS=(arm,)), collect=collect, summarize=summarize)):
        return live.frozen.compare(panel, identity, namespace=namespace)


def compare(panel, identity, *, namespace):
    outcomes, header = {}, None
    for arm in ARMS:
        result = case(panel, identity, delayed_motion=arm in (MOTION, PRIMARY),
                      joint_replies=arm in (REPLIES, PRIMARY), namespace=namespace)
        outcomes[arm] = result.pop('arms')[live.PRIMARY]
        if header is not None and header != result:
            raise ValueError('the four frozen portfolios must have paired histories and clocks')
        header = result
    return dict(header, arms=outcomes)


def cell(panel, rows, arm):
    with patch.object(live.frozen, 'ARMS_PATCH', ARMS_PATCH):
        result = live.frozen.cell(panel, rows, arm)
    if result['family'] == panel.REFUSAL:
        return result
    result['final_lift_vs_delayed'] = safety.bounded_lower([row['arms'][arm]['scores']['final']['gain']
                                                          - row['arms'][MOTION]['scores']['final']['gain'] for row in rows])
    final_routes = []
    for row in rows:
        active = row['arms'][arm]
        finish = row['clocks']['final']
        if active['scores']['final']['active']:
            incumbent = next(trial for trial in reversed(active['trials'])
                             if trial['approval'] and trial['finish'] <= finish)
            final_routes.append(incumbent['route'])
    mechanisms = (('delayed', coded.TAG, arm in (MOTION, PRIMARY)),
                  ('joint_reply', replies.TAG, arm in (REPLIES, PRIMARY)))
    for name, route, enabled in mechanisms:
        approvals = [[trial for trial in row['arms'][arm]['trials']
                      if enabled and trial['approval'] and trial['route'] == route]
                     for row in rows]
        result[f'{name}_admission_draws'] = sum(bool(history) for history in approvals)
        result[f'{name}_repair_draws'] = sum(any(trial['start'] >= row['switch'] and
                                                trial['finish'] <= row['clocks']['final'] for trial in history)
                                             for row, history in zip(rows, approvals, strict=True))
        result[f'{name}_early_repair_draws'] = sum(any(trial['start'] >= row['switch'] and
                                                      trial['finish'] <= row['clocks']['early'] for trial in history)
                                                   for row, history in zip(rows, approvals, strict=True))
        result[f'{name}_active_draws'] = final_routes.count(route) if enabled else 0
    return result


def verdict(panel, cells):
    roster = {(family, law, arm) for family in panel.FAMILIES for law in panel.regimes(family) for arm in ARMS}
    if len(cells) != len(roster) or {(row['family'], row['law'], row['arm']) for row in cells} != roster:
        raise ValueError('require every registered family, law and arm')
    primary = [row for row in cells if row['arm'] == PRIMARY and row['family'] != panel.REFUSAL]
    ordinary = [row for row in primary if row['law'] in REGIMES]
    adverse = [row for row in primary if row['law'] not in REGIMES]
    nominated = [row for row in ordinary if panel.NOMINATIONS[row['family']] == row['law']]
    if (len(ordinary), len(adverse), len(nominated)) != (20, 8, 4):
        raise ValueError('require four distinct nominated edits and all ordinary and adverse laws')
    lifted = [row for row in nominated if row['final_lift'] >= .05 and row['sampled_lift'] >= .05]
    routes = {name: sorted(row['family'] for row in lifted if row[f'{name}_active_draws'])
              for name in ('delayed', 'joint_reply')}
    gates = dict(
        late_joint_80=all(row['final_joint_80'] and row['sampled_joint_80'] for row in ordinary),
        early_joint_80=all(row['early_joint_80'] for row in nominated),
        distinct_transfer=len(lifted) >= 2 and any(first != second for first in routes['delayed']
                                                   for second in routes['joint_reply']),
        preservation=all(min(row['final_lift_vs_delayed'], row['warm_lift'],
                             row['sequence_preservation'], row['sequence_drag']) >= -.05 for row in ordinary),
        harm=all(row['unconditional_upper'] <= .05 and
                 (row['conditional_upper'] is None or row['conditional_upper'] <= .05) for row in primary),
        adverse_decline=all(row['adverse_active_upper'] <= .05 for row in adverse),
        stationary_alarm=all(row['alarm_upper'] <= .05 for row in ordinary if row['law'] == 'stationary'),
        scope=all(row['paid_losses'] == row['scope_failures'] == 0 for row in primary),
        refusal=all(row['refused'] == row['draws'] and row['refusal_upper'] <= .05
                    for row in cells if row['family'] == panel.REFUSAL),
    )
    return dict(gates=gates, passed=all(gates.values()), lifted_families=sorted(row['family'] for row in lifted),
                routes=routes, late_joint_80=sum(row['sampled_joint_80'] and row['final_joint_80'] for row in ordinary),
                late_joint_90=sum(row['sampled_joint_90'] and row['final_joint_90'] for row in ordinary),
                early_joint_80=sum(row['early_joint_80'] for row in nominated),
                early_joint_90=sum(row['early_joint_90'] for row in nominated))
