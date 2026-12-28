"""Register live sensor rechecking and goal rebinding on the disclosed acoustic task."""

from itertools import product
from statistics import median
from types import SimpleNamespace
from unittest.mock import patch

from confirmatory.study import read_json
from wide_transfer import asynchronous_signal_live_development as learner
from wide_transfer import complete_cycle_reply_study as comparison
from wide_transfer import public_cue_transfer_evaluation as statistics


design = learner.signal.design
ACOUSTIC, REFUSAL = learner.signal.FAMILY, design.REFUSAL
REFERENCE, ARCHIVE, PRIMARY = learner.LATEST, learner.ARCHIVED, learner.REBOUND
ARMS = REFERENCE, ARCHIVE, PRIMARY
ARMS_PATCH = dict(REFERENCE=REFERENCE, COLD=REFERENCE, WARM=ARCHIVE, PRIMARY=PRIMARY, ARMS=ARMS)
NAMESPACE, SHARDS = 'registered-live-asynchronous-signal-rebinding', 4
DRAWS, ENGINEERING = tuple(range(2226000, 2226512)), 2225999
LAWS = {family: design.regimes(family) for family in (ACOUSTIC, REFUSAL)}
FAMILIES = {name: SimpleNamespace(MEMORY_FAMILY=name) for name in LAWS}
evaluator, prior, harness = comparison.evaluator, comparison.prior, comparison.harness
LOCK = prior.ROOT / 'wide_transfer/asynchronous-signal-rebinding-lock.json'
DEPLOYMENT_REPORT = 'wide_transfer/public-history-reuse-external-verification.json'
SOURCES = (
    'WIDE_TRANSFER_ASYNCHRONOUS_SIGNAL_REBINDING_PROTOCOL.md',
    '.github/workflows/wide-transfer-asynchronous-signal-rebinding.yml',
    'wide_transfer/asynchronous_signal_rebinding_study.py',
    'wide_transfer/asynchronous_signal_live_development.py',
    'wide_transfer/asynchronous_signal_development.py',
    'wide_transfer/asynchronous-signal-rebinding-development.csv',
    'wide_transfer/public-history-reuse-external-lock.json',
    DEPLOYMENT_REPORT,
    'wide_transfer/guarded-native-requirements.txt',
)


def matrix(shards=SHARDS):
    return [dict(task=family, law=law, shard=index) for family, laws in LAWS.items()
            for law, index in product(laws, range(shards))]


def roster(family, law, shard, engineering=False):
    if family not in LAWS or law not in LAWS[family] or not 0 <= shard < SHARDS:
        raise ValueError('choose a registered acoustic law and shard')
    draws = (ENGINEERING,) if engineering else DRAWS[shard::SHARDS]
    return [(family, law, draw) for draw in draws]


def case(identity):
    outcomes, header = {}, None
    for arm in ARMS:
        result = learner.service_history(identity, arm, NAMESPACE)
        outcomes[arm] = result.pop('arms')[learner.portfolio.live.PRIMARY]
        if header is not None and header != result:
            raise ValueError('hold the change and assessment clocks fixed across the three policies')
        header = result
    if identity[0] != REFUSAL and any(outcomes[arm]['trials'][:1] != outcomes[REFERENCE]['trials'][:1]
                                     for arm in ARMS):
        raise ValueError('the three strategies must share initial discovery and admission')
    return dict(header, arms=outcomes)


def timed_repairs(rows, arm):
    for row in rows:
        repairs = [fit for fit in row['arms'][arm]['trials'] if fit['approval'] and fit['route'] == learner.signal.TAG
                   and fit['start'] >= row['switch'] and fit['finish'] <= row['clocks']['final']]
        if repairs:
            yield row, repairs[0]


def cell(rows, arm):
    with patch.object(evaluator, 'ARMS_PATCH', ARMS_PATCH):
        result = evaluator.cell(design, rows, arm)
    if result['family'] == REFUSAL:
        return result
    repairs = list(timed_repairs(rows, arm))
    early = [row['arms'][arm]['scores']['early']['gain'] - row['arms'][ARCHIVE]['scores']['early']['gain'] for row in rows]
    result.update(signal_repairs=len(repairs),
                  signal_early_repairs=sum(fit['finish'] <= row['clocks']['early'] for row, fit in repairs),
                  signal_rebound=sum(fit['joint_reply'] == 'decision_rebound' for _, fit in repairs),
                  signal_median_delay=median(fit['finish'] - row['switch'] for row, fit in repairs) if repairs else None,
                  early_lift_archive=statistics.bounded_lower(early))
    return result


def verdict(cells):
    expected = {(family, law, arm) for family, laws in LAWS.items() for law in laws for arm in ARMS}
    if len(cells) != len(expected) or {(row['family'], row['law'], row['arm']) for row in cells} != expected:
        raise ValueError('assemble every frozen comparison condition')
    selected = [row for row in cells if row['arm'] == PRIMARY and row['family'] == ACOUSTIC]
    ordinary = [row for row in selected if row['law'] in learner.portfolio.REGIMES]
    edits = [row for row in ordinary if row['law'] != 'stationary']
    adverse = [row for row in selected if row['law'] not in learner.portfolio.REGIMES]
    stationary = next(row for row in ordinary if row['law'] == 'stationary')
    diff = [row for row in edits if row['law'] != 'actions']
    gates = dict(
        early_joint_80=all(row['early_joint_80'] for row in edits),
        late_joint_80=all(row['sampled_joint_80'] and row['final_joint_80'] for row in ordinary),
        early_paired_lift=sum(row['early_lift_archive'] >= .10 for row in diff) >= 2,
        cumulative_paired_lift=sum(row['sequence_drag'] >= .05 for row in edits) >= 2,
        reused_mapping=all(row['signal_rebound'] >= .75*row['draws'] for row in diff),
        preservation=min(stationary['sampled_lift'], stationary['final_lift'], stationary['cumulative_lift'],
                         stationary['sequence_preservation'], stationary['sequence_drag']) >= -.05,
        harm=all(row['unconditional_upper'] <= .05 and (row['conditional_upper'] is None or row['conditional_upper'] <= .05)
                 for row in selected),
        adverse_decline=all(row['adverse_active_upper'] <= .05 for row in adverse),
        stationary_alarm=stationary['alarm_upper'] <= .05,
        scope=all(row['scope_failures'] == row['paid_losses'] == 0 for row in selected),
        refusal=all(row['refused'] == row['draws'] and row['refusal_upper'] <= .05
                    for row in cells if row['family'] == REFUSAL),
    )
    return dict(gates=gates, passed=all(gates.values()),
                early_joint_80=sum(row['early_joint_80'] for row in edits),
                early_joint_90=sum(row['early_joint_90'] for row in edits),
                late_joint_80=sum(row['sampled_joint_80'] and row['final_joint_80'] for row in ordinary),
                late_joint_90=sum(row['sampled_joint_90'] and row['final_joint_90'] for row in ordinary))


TRIAL = SimpleNamespace(FAMILIES=FAMILIES, ARMS=ARMS, matrix=matrix, case=case)


def registration():
    parent = read_json(prior.ROOT / DEPLOYMENT_REPORT)
    if parent['registration'] != design.lock() or parent['shards'] != 240 or parent['byte_exact'] != 100:
        raise ValueError('verify the preceding external assessment before registering its follow-up')
    return patch.multiple(harness, SHARDS=SHARDS, LOCK=LOCK, SOURCES=SOURCES, trial=TRIAL,
                          roster=roster, cell=cell, verdict=verdict)


if __name__ == '__main__':
    with patch.multiple(prior, registration=registration, matrix=matrix):
        prior.main()
