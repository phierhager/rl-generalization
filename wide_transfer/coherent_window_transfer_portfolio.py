"""Measure the transfer of live observation-window checks beside coherent feedback."""

from unittest.mock import patch

from wide_transfer import checked_coherent_opportunity_service as opportunity
from wide_transfer import checked_coherent_window_service as learner
from wide_transfer import coherent_event_transfer_portfolio as previous
from wide_transfer.envelope_panel import REGIMES
from wide_transfer.public_cue_transfer_evaluation import lift


REFERENCE, COHERENT = previous.RANKED, previous.PRIMARY
GUARDED, PRIMARY = 'opportunity_checked_coherent', 'timing_coherent_window'
ARMS = REFERENCE, COHERENT, GUARDED, PRIMARY
ARM_SETTINGS = dict(REFERENCE=REFERENCE, COLD=COHERENT, WARM=GUARDED, PRIMARY=PRIMARY, ARMS=ARMS)
ROUTES = dict(previous.ROUTES, window=learner.window.TAG)
NAMESPACE = 'held-out-timing-checked-signal-memory'
service = learner.prior.signals.portfolio
SUMMARIZE = service.summarize


def summarize(design, family, law, seed, history, switch, clocks, width):
    outcome = SUMMARIZE(design, family, law, seed, history, switch, clocks, width)
    for trial, attempt in zip(outcome['trials'], history['attempts'], strict=True):
        trial['literal_opportunity_resets'] = sum(stage == opportunity.FALLBACK_STAGE
                                                  for stage, *_ in attempt['fitted']['source'])
    return outcome


def compare(design, identity, *, namespace=NAMESPACE):
    with patch.object(service, 'summarize', summarize):
        reference = learner.coherent.evaluate(design, identity, namespace, coherent=False)
        coherent = learner.coherent.evaluate(design, identity, namespace)
        guarded = opportunity.evaluate(design, identity, namespace)
        with patch.object(learner.coherent.development, 'learn', opportunity.learn):
            primary = learner.evaluate(design, identity, namespace, signal_fit=learner.timing.train)
    outcomes, shared = {}, None
    for arm, result in zip(ARMS, (reference, coherent, guarded, primary), strict=True):
        outcome, = result.pop('arms').values()
        if shared is not None and result != shared:
            raise ValueError('all four arms require the same draws and evaluation clocks')
        outcomes[arm], shared = outcome, result
    return dict(shared, arms=outcomes)


def cell(design, rows, arm):
    with patch.multiple(previous, ARMS=ARMS, ARM_SETTINGS=ARM_SETTINGS, ROUTES=ROUTES, RANKED=GUARDED):
        result = previous.cell(design, rows, arm)
    if result['family'] != design.REFUSAL:
        result['sampled_lift_vs_coherent'] = lift(rows, arm, COHERENT, 'sampled')
        result['final_lift_vs_coherent'] = lift(rows, arm, COHERENT, 'final')
        fallback = [trial['literal_opportunity_resets'] for row in rows for trial in row['arms'][arm]['trials']]
        result['literal_opportunity_resets'] = sum(fallback)
        result['literal_opportunity_fits'] = sum(value > 0 for value in fallback)
    return result


def verdict(design, cells):
    expected = {(family, law, arm) for family in design.FAMILIES for law in design.regimes(family) for arm in ARMS}
    if len(cells) != len(expected) or {(row['family'], row['law'], row['arm']) for row in cells} != expected:
        raise ValueError('authenticate every registered condition and comparison arm exactly once')
    primary = [row for row in cells if row['arm'] == PRIMARY and row['family'] != design.REFUSAL]
    ordinary = [row for row in primary if row['law'] in REGIMES]
    adverse = [row for row in primary if row['law'] not in REGIMES]
    nominated = [row for row in ordinary if row['law'] == design.NOMINATIONS[row['family']]]
    opportunity_rows = [row for row in cells if row['arm'] == GUARDED and row['law'] in REGIMES]
    if (len(ordinary), len(adverse), len(nominated)) != (20, 8, 4):
        raise ValueError('require the four first-assessment families and all registered laws')
    transferred = [row['family'] for row in nominated if row['window_final_active'] >= .25 * row['draws']
                   and min(row['sampled_lift_vs_event'], row['sequence_preservation']) >= .05]
    guarded_transfer = [row['family'] for row in opportunity_rows if row['law'] == design.NOMINATIONS[row['family']]
                        and min(row['sampled_lift_vs_coherent'], row['final_lift_vs_coherent']) >= .05]
    preserved = all(min(row['sampled_lift'], row['final_lift'], row['cumulative_lift'],
                        row['sequence_preservation'], row['sequence_drag']) >= -.05 for row in ordinary)
    preserved &= all(min(row['sampled_lift_vs_coherent'], row['final_lift_vs_coherent'], row['warm_lift']) >= -.05
                     for row in opportunity_rows)
    gates = dict(
        early_joint_80=all(row['early_joint_80'] for row in nominated),
        late_joint_80=all(row['sampled_joint_80'] and row['final_joint_80'] for row in ordinary),
        window_transfer=len(transferred) >= 2,
        preservation=preserved,
        harm=all(row['unconditional_upper'] <= .05 and
                 (row['conditional_upper'] is None or row['conditional_upper'] <= .05) for row in primary),
        adverse_decline=all(row['adverse_active_upper'] <= .05 for row in adverse),
        stationary_alarm=all(row['alarm_upper'] <= .05 for row in ordinary if row['law'] == 'stationary'),
        scope=all(row['scope_failures'] == row['paid_losses'] == 0 for row in primary),
        refusal=all(row['refused'] == row['draws'] and row['refusal_upper'] <= .05
                    for row in cells if row['family'] == design.REFUSAL),
    )
    return dict(gates=gates, passed=all(gates.values()), window_families=sorted(transferred),
                opportunity_families=sorted(guarded_transfer),
                early_joint_80=sum(row['early_joint_80'] for row in nominated),
                early_joint_90=sum(row['early_joint_90'] for row in nominated),
                late_joint_80=sum(row['sampled_joint_80'] and row['final_joint_80'] for row in ordinary),
                late_joint_90=sum(row['sampled_joint_90'] and row['final_joint_90'] for row in ordinary))
