"""Evaluate delayed-response identification, withdrawal and recertification in live service."""

from contextlib import nullcontext
from functools import partial
from itertools import product
from statistics import median
from types import SimpleNamespace
from unittest.mock import patch

from wide_transfer import clock_context_motion as coded
from wide_transfer import delayed_motion_live_service as learner
from wide_transfer import delayed_motion_witness_study as fixed
from wide_transfer import evidence_selected_qualification as scores
from wide_transfer import randomized_motion_live_study as live


harness, evaluator, service = live.harness, live.frozen, live.frozen.learner
BASE_COLLECT = evaluator.collect
REFERENCE, ONE_STEP, COLD, PRIMARY = 'completion_watch', 'pulse_witness_live', 'delayed_motion_cold', 'delayed_motion_archive'
ARMS = REFERENCE, ONE_STEP, COLD, PRIMARY
ARMS_PATCH = dict(REFERENCE=REFERENCE, COLD=COLD, WARM=ONE_STEP, PRIMARY=PRIMARY, ARMS=ARMS)
SHARDS, DRAWS, ENGINEERING = 4, tuple(range(2214000, 2214512)), 2213999
NAMESPACE = 'disclosed-live-delayed-action-response'
SHEAR, EMITTER, REFUSAL = fixed.SHEAR, fixed.EMITTER, fixed.REFUSAL
LAWS = dict(fixed.LAWS, **{EMITTER: live.fixed.LAWS[EMITTER]})
FAMILIES = {family: SimpleNamespace(MEMORY_FAMILY=family) for family in LAWS}
LOCK = fixed.prior.ROOT / 'wide_transfer/delayed-motion-live-lock.json'
FIXED_REPORT = 'wide_transfer/delayed-motion-witness-verification.json'
EXPECTED_FIXED = '4ad2150ea86fadc958b3805e842588fc0345d020edb8f99f3df1c434e4950f04'
SOURCES = (
    'WIDE_TRANSFER_DELAYED_MOTION_LIVE_PROTOCOL.md',
    '.github/workflows/wide-transfer-delayed-motion-live.yml',
    'wide_transfer/delayed_motion_live_service.py',
    'wide_transfer/delayed_motion_live_study.py',
    'wide_transfer/delayed-motion-witness-lock.json',
    'wide_transfer/delayed-motion-witness-verdict.json',
    FIXED_REPORT,
    'wide_transfer/randomized-motion-transfer-external-lock.json',
    'wide_transfer/randomized-motion-live-lock.json',
    'wide_transfer/clock_context_motion_service.py',
    'wide_transfer/clock_context_motion_evaluation.py',
    'wide_transfer/guarded-native-requirements.txt',
)


def matrix(shards=SHARDS):
    return [dict(task=family, law=law, shard=shard) for family, laws in LAWS.items()
            for law, shard in product(laws, range(shards))]


def roster(family, law, shard, engineering=False):
    if family not in LAWS or law not in LAWS[family] or not 0 <= shard < SHARDS:
        raise ValueError('choose a registered family, law and shard')
    draws = (ENGINEERING,) if engineering else DRAWS[shard::SHARDS]
    return [(family, law, draw) for draw in draws]


def collect_lagged(arm, design, family, law, switch, seed, _arm, *, fragment_transformations):
    surveys = []

    def nominate(world, reference, capability, cutoff, attempt):
        start = world.spent
        rules, proof = learner.nominate(world, reference, capability, cutoff, attempt)
        surveys.append(dict(start=start, finish=world.spent, proposed=bool(rules), **proof))
        return {coded.CONDITIONED: rules}, proof

    with patch.object(coded, 'nominate', nominate), patch.object(service, 'run', partial(learner.run, reuse=arm == PRIMARY)):
        history = BASE_COLLECT(design, family, law, switch, seed, evaluator.PRIMARY,
                               fragment_transformations=fragment_transformations)
    if not history.get('refused'):
        history['motion_surveys'] = surveys
    return history


def case(identity):
    design = fixed.panel(identity[0])
    outcomes = {}
    header = None
    for arm in ARMS:
        slots = dict.fromkeys(('REFERENCE', 'COLD', 'WARM', 'PRIMARY'), arm)
        if arm in (COLD, PRIMARY):
            collector = partial(collect_lagged, arm)
            restore = patch.object(coded, 'restore', learner.restore)
        else:
            collector = live.collect_for(live.COLD if arm == REFERENCE else live.PRIMARY)
            restore = nullcontext()
        with (restore, patch.multiple(evaluator, ARMS_PATCH=dict(slots, ARMS=(arm,)), collect=collector,
                                     summarize=live.summarize)):
            result = evaluator.compare(design, identity, namespace=NAMESPACE)
        outcomes[arm] = result.pop('arms')[arm]
        if header is not None and result != header:
            raise ValueError('the arms must preserve the paired edit, world and evaluation clocks')
        header = result
    return dict(header, arms=outcomes)


def cell(rows, arm):
    with patch.multiple(live, ARMS_PATCH=ARMS_PATCH, REFUSAL=REFUSAL, panel=fixed.panel):
        result = live.cell(rows, arm)
    if result['family'] == REFUSAL:
        return result
    repairs = []
    early_repairs = 0
    if result['law'] != 'stationary':
        for row in rows:
            first = next((trial for trial in row['arms'][arm]['trials'] if trial['clock_motion_approval']
                          and row['switch'] <= trial['start'] and trial['finish'] <= row['clocks']['final']), None)
            if first is not None:
                repairs.append(first['finish'] - row['switch'])
                early_repairs += first['finish'] <= row['clocks']['early']
    return dict(result, median_checked_repair=median(repairs) if repairs else None,
                early_checked_repairs=early_repairs,
                final_lift_vs_cold=scores.bounded_lower([row['arms'][arm]['scores']['final']['gain']
                                                       - row['arms'][COLD]['scores']['final']['gain'] for row in rows]),
                early_lift_vs_cold=scores.bounded_lower([row['arms'][arm]['scores']['early']['gain']
                                                       - row['arms'][COLD]['scores']['early']['gain'] for row in rows]),
                cumulative_lift_vs_cold=scores.bounded_lower([row['arms'][arm]['cumulative_gain']
                                                            - row['arms'][COLD]['cumulative_gain'] for row in rows]))


def verdict(cells):
    roster_keys = {(family, law, arm) for family, laws in LAWS.items() for law, arm in product(laws, ARMS)}
    if len(cells) != len(roster_keys) or {(row['family'], row['law'], row['arm']) for row in cells} != roster_keys:
        raise ValueError('require the frozen report roster')
    primary = {(row['family'], row['law']): row for row in cells if row['arm'] == PRIMARY}
    target = [row for row in primary.values() if row['family'] != REFUSAL]
    ordinary = [row for row in target if row['law'] not in fixed.ADVERSE]
    adverse = [row for row in target if row['law'] in fixed.ADVERSE]
    expected_repair = ('dynamics', 'objective', 'actions')
    shear = {law: primary[SHEAR, law] for law in LAWS[SHEAR]}
    emitter = {law: primary[EMITTER, law] for law in LAWS[EMITTER]}
    late = lambda row: row['sampled_joint_80'] and row['final_joint_80']
    remaining = [row for row in ordinary if (row['family'] not in (SHEAR, EMITTER) or row['law'] == 'observation')]
    gates = dict(
        shear_late_joint_80=all(late(shear[law]) for law in ('stationary', *expected_repair)),
        early_joint_80=shear['dynamics']['early_joint_80'] and shear['objective']['early_joint_80'],
        dynamics_lift=shear['dynamics']['final_lift'] >= .05 and shear['dynamics']['sequence_preservation'] >= .05,
        reuse_lift=any(shear[law]['early_lift_vs_cold'] >= .10 and
                       shear[law]['cumulative_lift_vs_cold'] >= .05 for law in expected_repair),
        recertification=all(shear[law]['clock_motion_repairs'] >= .8 * shear[law]['draws']
                            for law in ('objective', 'actions')),
        emitter_preservation=all(late(emitter[law]) and emitter[law]['sequence_preservation'] >= -.05
                                 for law in ('stationary', *expected_repair)),
        preservation=all(row['final_lift'] >= -.05 and row['cumulative_lift'] >= -.05 for row in remaining),
        harm=all(row['unconditional_upper'] <= .05
                 and (row['conditional_upper'] is None or row['conditional_upper'] <= .05) for row in target),
        adverse_decline=all(row['adverse_active_upper'] <= .05 for row in adverse),
        stationary_alarm=all(row['alarm_upper'] <= .05 for row in ordinary if row['law'] == 'stationary'),
        scope=all(row['scope_failures'] == row['paid_losses'] == 0 for row in target),
        refusal=all(row['refused'] == row['draws'] and row['refusal_upper'] <= .05
                    for row in cells if row['family'] == REFUSAL),
    )
    early = [shear[law] for law in expected_repair]
    return dict(gates=gates, passed=all(gates.values()), late_joint_80=sum(late(row) for row in ordinary),
                late_joint_90=sum(row['sampled_joint_90'] and row['final_joint_90'] for row in ordinary),
                early_joint_80=sum(row['early_joint_80'] for row in early),
                early_joint_90=sum(row['early_joint_90'] for row in early))


TRIAL = SimpleNamespace(FAMILIES=FAMILIES, ARMS=ARMS, matrix=matrix, case=case)


def registration():
    with fixed.registration():
        receipt = harness.read_json(fixed.prior.ROOT / FIXED_REPORT)
        if harness.seal() != EXPECTED_FIXED or receipt['registration'] != EXPECTED_FIXED or receipt['byte_exact'] != 46:
            raise ValueError('authenticate the fixed-law study before registering the live comparison')
    return patch.multiple(harness, LOCK=LOCK, SOURCES=SOURCES, SHARDS=SHARDS, trial=TRIAL,
                          roster=roster, cell=cell, verdict=verdict)


if __name__ == '__main__':
    with patch.multiple(fixed.prior, registration=registration, matrix=matrix):
        fixed.prior.main()
