"""Combine evidence-budgeted search with checked history structure and rebinding."""

from functools import partial
from statistics import mean
from unittest.mock import patch

from wide_transfer import exclusive_readout_live_development as replies
from wide_transfer import return_map_transfer_portfolio as original
from wide_transfer import return_probe_budget_learner as budget
from wide_transfer import variable_history_transfer_portfolio as previous
from wide_transfer.envelope_panel import REGIMES
from wide_transfer.public_cue_transfer_evaluation import lift


live = replies.live
BASE, BUDGET, STRUCTURE, PRIMARY = 'previous_return_map', 'allocated_return_probes', 'fresh_reply_structure', 'rechecked_reply_structure'
ARMS = BASE, BUDGET, STRUCTURE, PRIMARY
ARM_SETTINGS = dict(REFERENCE=BASE, COLD=BUDGET, WARM=STRUCTURE, PRIMARY=PRIMARY, ARMS=ARMS)
ROUTES = dict(original.ROUTES, schedule=budget.TAG, exclusive=replies.TAG)
NAMESPACE = 'held-out-evidence-allocated-and-exclusive-replies'


def evaluate(design, identity, arm, namespace):
    values = dict(fresh_models=0, supported_refreshes=0, archive_nominations=0)
    if arm in (STRUCTURE, PRIMARY):
        acquire = partial(replies.collect, reuse=arm == PRIMARY, metrics=values)
        prior = live.service.learner.prior
        with (patch.multiple(live, restore=replies.restore, collect=acquire),
              patch.object(prior, 'DECLARED_ROUTES', (*prior.DECLARED_ROUTES, replies.TAG))):
            result = budget.evaluate(design, identity, budget.PRIMARY, namespace=namespace)
    else:
        result = budget.evaluate(design, identity, budget.REFERENCE if arm == BASE else budget.PRIMARY, namespace=namespace)
    trace, = result['arms'].values()
    if not trace.get('refused'):
        trace['return_map_evidence'].update(values)
    return result


def compare(design, identity, *, namespace=NAMESPACE):
    records, shared = {}, None
    for arm in ARMS:
        result = evaluate(design, identity, arm, namespace)
        outcome, = result.pop('arms').values()
        if shared is not None and shared != result:
            raise ValueError('keep the draw and recovery clocks fixed for every portfolio')
        records[arm], shared = outcome, result
    return dict(shared, arms=records)


def cell(design, rows, arm):
    with patch.multiple(previous, ARMS=ARMS, ARM_SETTINGS=ARM_SETTINGS, ROUTES=ROUTES, EVENT=BUDGET):
        result = previous.cell(design, rows, arm)
    if result['family'] == design.REFUSAL:
        return result
    traces = [row['arms'][arm]['return_map_evidence'] for row in rows]
    result.update(
        map_charge=mean(trace['map_charge'] for trace in traces),
        map_stop_draws=sum(trace['stopped'] > 0 for trace in traces),
        schedule_charge=mean(trace['schedule_charge'] for trace in traces),
        reply_fit_draws=sum(trace['fresh_models'] > 0 for trace in traces),
        reply_recheck_draws=sum(trace['supported_refreshes'] > 0 for trace in traces),
        reply_rebind_draws=sum(trace['archive_nominations'] > 0 for trace in traces),
        early_lift_vs_budget=lift(rows, arm, BUDGET, 'early'),
        sampled_lift_vs_budget=lift(rows, arm, BUDGET, 'sampled'),
        final_lift_vs_budget=lift(rows, arm, BUDGET, 'final'),
        cumulative_lift_vs_budget=lift(rows, arm, BUDGET, 'cumulative'),
        early_lift_vs_fresh=lift(rows, arm, STRUCTURE, 'early'),
        cumulative_lift_vs_fresh=lift(rows, arm, STRUCTURE, 'cumulative'),
    )
    return result


def verdict(design, cells):
    expected = {(family, law, arm) for family in design.FAMILIES for law in design.regimes(family) for arm in ARMS}
    index = {(row['family'], row['law'], row['arm']): row for row in cells}
    if len(index) != len(cells) or set(index) != expected:
        raise ValueError('report every registered comparison condition once')
    main = [row for row in cells if row['arm'] == PRIMARY and row['family'] in design.NOMINATIONS]
    ordinary = [row for row in main if row['law'] in REGIMES]
    adverse = [row for row in main if row['law'] not in REGIMES]
    nominated = [row for row in ordinary if row['law'] == design.NOMINATIONS[row['family']]]
    if (len(ordinary), len(adverse), len(nominated)) != (20, 8, 4):
        raise ValueError('score the complete four-family, five-law roster and adverse controls')
    schedules, structured, faster = [], [], []
    for row in nominated:
        family, law = row['family'], row['law']
        counterpart = index[family, law, BUDGET]
        if (counterpart['schedule_final_active'] >= .25*row['draws'] and
                min(counterpart['sampled_lift'], counterpart['final_lift'], counterpart['cumulative_lift']) >= .05):
            schedules.append(family)
        if (row['exclusive_final_active'] >= .25*row['draws'] and
                min(row['sampled_lift_vs_budget'], row['final_lift_vs_budget'], row['cumulative_lift_vs_budget']) >= .05):
            structured.append(family)
        if (row['exclusive_early_repaired'] >= .25*row['draws'] and row['reply_rebind_draws'] >= .25*row['draws'] and
                min(row['early_lift_vs_fresh'], row['cumulative_lift_vs_fresh']) >= .05):
            faster.append(family)
    gates = dict(
        early_joint_80=all(row['early_joint_80'] for row in nominated),
        late_joint_80=all(row['sampled_joint_80'] and row['final_joint_80'] for row in ordinary),
        distinct_transfer=any(schedule != reply for schedule in schedules for reply in structured),
        faster_recognition=bool(faster),
        preservation=all(min(row['sampled_lift'], row['final_lift'], row['cumulative_lift'],
                             row['sampled_lift_vs_budget'], row['final_lift_vs_budget'],
                             row['cumulative_lift_vs_budget']) >= -.05 for row in ordinary),
        harm=all(row['unconditional_upper'] <= .05 and
                 (row['conditional_upper'] is None or row['conditional_upper'] <= .05) for row in main),
        adverse_decline=all(row['adverse_active_upper'] <= .05 for row in adverse),
        stationary_alarm=all(row['alarm_upper'] <= .05 for row in ordinary if row['law'] == 'stationary'),
        scope=all(row['paid_losses'] == row['scope_failures'] == 0 for row in main),
        refusal=all(row['refused'] == row['draws'] and row['refusal_upper'] <= .05
                    for row in cells if row['family'] == design.REFUSAL),
    )
    return dict(gates=gates, passed=all(gates.values()), schedule_families=sorted(schedules),
                structured_families=sorted(structured), fast_repair_families=sorted(faster),
                early_joint_80=sum(row['early_joint_80'] for row in nominated),
                early_joint_90=sum(row['early_joint_90'] for row in nominated),
                late_joint_80=sum(row['sampled_joint_80'] and row['final_joint_80'] for row in ordinary),
                late_joint_90=sum(row['sampled_joint_90'] and row['final_joint_90'] for row in ordinary))
