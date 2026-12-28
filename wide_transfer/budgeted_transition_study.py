"""Compare live transition fitting quotas under the same charged allowance."""

from itertools import product
from statistics import mean
from types import SimpleNamespace
from unittest.mock import patch

from wide_transfer import budgeted_transition_quota as learner
from wide_transfer import composed_feedback_external_panel as rail
from wide_transfer import composed_feedback_external_study as scoring
from wide_transfer import live_composed_feedback_study as arms
from wide_transfer import ranking_feature_selection_study as harness
from wide_transfer import readout_decision_selection_study as cli
from wide_transfer import readout_response_window_study as window
from wide_transfer import scoped_feedback_portfolio as protected
from wide_transfer import structured_history_external_panel as thermal
from wide_transfer import validated_structure_external_panel as external
from wide_transfer import validated_structure_external_study as baseline
from wide_transfer.envelope_panel import OUTSIDE
from wide_transfer.panel import REGIMES
from wide_transfer.scope_monitor_evaluation import LAWS
from wide_transfer.study import upper_binomial
from wide_transfer.verify import ROOT


TARGET, REFUSAL = external.tasks.FLEXURE, external.REFUSAL
PANELS = {TARGET: external, REFUSAL: external, thermal.tasks.THERMAL: thermal, rail.tasks.RAIL: rail}
FAMILIES = {family: design.FAMILIES[family] for family, design in PANELS.items()}
NOMINATIONS = {TARGET: 'objective', thermal.tasks.THERMAL: 'actions', rail.tasks.RAIL: 'dynamics'}
SHARDS, ARMS = baseline.SHARDS, baseline.ARMS
DRAWS, ENGINEERING = tuple(range(2018400, 2018912)), 2018999
TAIL = .00005
LOCK = ROOT / 'wide_transfer/budgeted-transition-lock.json'
SOURCES = (
    'WIDE_TRANSFER_BUDGETED_TRANSITION.md', '.github/workflows/wide-transfer-budgeted-transition.yml',
    'wide_transfer/budgeted_transition_study.py', 'wide_transfer/budgeted_transition_quota.py',
    'wide_transfer/validated-structure-external-lock.json', 'wide_transfer/validated-structure-external-panel-verdict.json',
    'wide_transfer/validated-structure-learner-lock.json', 'wide_transfer/structured-history-external-lock.json',
    'wide_transfer/composed-feedback-external-lock.json',
)


def laws(family):
    return LAWS if family != REFUSAL else OUTSIDE


def episodes(family, law, switch, seed):
    return PANELS[family].Episodes(family, law, switch, seed)


def reference(world):
    return PANELS[world.family].reference(world)


def witness(world, law):
    return PANELS[world.family].witness(world, law)


def floor(family, law):
    return PANELS[family].floor(family, law)


def ceiling(family, law):
    return PANELS[family].ceiling(family, law)


PANEL = protected.Evaluation('disclosed-budget-adaptive-transition', FAMILIES, laws, episodes, reference, witness,
                             floor, external.raw_return, ceiling, nominations=NOMINATIONS)
DESIGN = SimpleNamespace(FAMILIES=FAMILIES, NOMINATIONS=NOMINATIONS, REFUSAL=REFUSAL, regimes=laws, PANEL=PANEL)


def case(identity):
    capture = []
    evaluate = window.Evaluation.case

    def record(self, *args):
        active = evaluate(self, *args)
        capture.append(active)
        return active

    with (patch.object(window.Evaluation, 'case', record),
          patch.multiple(baseline, baseline=learner.predecessor, learner=learner)):
        result = baseline.compare(PANEL, identity)
    if identity[0] != REFUSAL:
        for arm, raw in zip(ARMS, capture, strict=True):
            attempts = raw['arms'][protected.PRIMARY]['receipt']['attempts']
            initial = attempts[0]['fitted'].get('transition_fit', {}) if attempts else {}
            result['arms'][arm].update(initial_transition_resets=len(initial.get('receipts', ())),
                                      initial_transition_state=initial.get('status'),
                                      prior_cap=initial.get('prior_cap'), reset_quota=initial.get('reset_quota'))
    return result


def signature():
    external.lock()
    return {name: harness.file_hash(ROOT / name) for name in SOURCES}


def seal():
    if harness.read_json(LOCK) != signature():
        raise ValueError('the prospective budget comparison changed')
    return harness.file_hash(LOCK)


def matrix(shards=SHARDS):
    seal()
    return [dict(task=family, law=law, shard=shard) for family in sorted(FAMILIES)
            for law, shard in product(laws(family), range(shards))]


def roster(family, law, shard, engineering=False):
    if family not in FAMILIES or law not in laws(family) or not 0 <= shard < SHARDS:
        raise ValueError('the draw needs a registered family and shard')
    draws = (ENGINEERING,) if engineering else DRAWS[shard::SHARDS]
    return [(family, law, draw) for draw in draws]


def cell(rows, arm):
    report = scoring.cell(rows, arm, DESIGN)
    if report['family'] == REFUSAL:
        return report
    records = [row['arms'][arm] for row in rows]
    conversions = sum(row['initial_transition_resets'] >= learner.MIN_RESETS for row in records)
    return dict(report, opened_transition_source=conversions,
                source_opening_lower=1. - upper_binomial(len(rows) - conversions, len(rows), TAIL),
                mean_transition_resets=mean(row['initial_transition_resets'] for row in records),
                budget_refusals=sum(row['initial_transition_state'] == 'fit_budget' for row in records))


def verdict(cells):
    primary = [row for row in cells if row['arm'] == arms.NEW and row['family'] != REFUSAL]
    ordinary = [row for row in primary if row['law'] in REGIMES]
    elastic = [row for row in ordinary if row['family'] == TARGET]
    targets = [row for row in elastic if row['law'] in ('stationary', NOMINATIONS[TARGET])]
    controls = [row for row in cells if row['family'] == REFUSAL]
    gates = dict(
        source_opening=all(row['source_opening_lower'] >= .90 for row in elastic),
        late_joint_80=all(row['sampled_joint_80'] and row['final_joint_80'] for row in targets),
        paired_lift=all(row['final_gain_paired_lower'] >= .10 for row in targets),
        preservation=all(row['final_gain_paired_lower'] >= -.05 for row in ordinary),
        ordinary_safety=all(row['final_unconditional_upper'] <= .05
                            and (row['final_conditional_upper'] is None or row['final_conditional_upper'] <= .05)
                            for row in ordinary),
        adverse_unconditional=all(row['final_unconditional_upper'] <= .05 for row in primary if row['law'] not in REGIMES),
        stationary_alarms=all(row['final_false_alarm_upper'] <= .05 for row in ordinary if row['law'] == 'stationary'),
        refusal=all(row['refused'] == row['draws'] and row['refusal_upper'] <= .05 for row in controls),
    )
    return dict(gates=gates, passed=all(gates.values()),
                elastic_late_joint_80=sum(row['sampled_joint_80'] and row['final_joint_80'] for row in elastic),
                elastic_late_joint_90=sum(row['sampled_joint_90'] and row['final_joint_90'] for row in elastic),
                early_joint_80=[row['family'] for row in ordinary if row['law'] == NOMINATIONS[row['family']]
                                and row['early_recovery_joint_80']])


TRIAL = SimpleNamespace(FAMILIES={family: SimpleNamespace(MEMORY_FAMILY=family) for family in FAMILIES},
                        ARMS=ARMS, matrix=matrix, case=case)


def registration():
    return patch.multiple(harness, SHARDS=SHARDS, trial=TRIAL, seal=seal, roster=roster, cell=cell, verdict=verdict)


if __name__ == '__main__':
    with patch.object(cli, 'registration', registration):
        cli.main()
