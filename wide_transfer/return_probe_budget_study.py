"""Register an evidence allocation comparison on fresh, disclosed development draws."""

from functools import partial
from importlib import import_module
from itertools import product
from pathlib import Path
from statistics import mean
import sys
from types import SimpleNamespace
from unittest.mock import patch

from confirmatory.study import file_hash, read_json
from wide_transfer import pressure_memory_transfer_external as wave
from wide_transfer import public_history_reuse_external_runner as runner
from wide_transfer import return_map_transfer_external as heldout
from wide_transfer import return_map_transfer_portfolio as original
from wide_transfer import return_probe_budget_learner as learner
from wide_transfer import variable_history_transfer_portfolio as previous
from wide_transfer.envelope_panel import REGIMES
from wide_transfer.public_cue_transfer_evaluation import lift
from wide_transfer.verify import ROOT


BASE = 'return-probe-budget-development'
NAMESPACE = 'disclosed-evidence-allocated-return-policies'
ARMS, SHARDS = learner.ARMS, 4
DRAWS, ENGINEERING = tuple(range(2240000, 2240256)), 2239999
FAMILIES = dict(heldout.FAMILIES, **{wave.tasks.WAVE: wave.FAMILIES[wave.tasks.WAVE]})
NOMINATIONS = dict(heldout.NOMINATIONS, **{wave.tasks.WAVE: 'objective'})
REFUSAL, STACK = heldout.REFUSAL, heldout.tasks.STACK
LOCK = ROOT / f'wide_transfer/{BASE}-lock.json'
PREVIOUS = ROOT / 'wide_transfer/return-map-transfer-external-verification.json'
SOURCES = (
    'WIDE_TRANSFER_RETURN_PROBE_BUDGET_DEVELOPMENT.md',
    '.github/workflows/wide-transfer-return-probe-budget.yml',
    'wide_transfer/return_probe_budget_learner.py',
    'wide_transfer/return_probe_budget_study.py',
    'wide_transfer/return_map_probe_diagnostics.py',
    'wide_transfer/return-map-probe-signed-development.csv',
    'wide_transfer/verify_return_probe_budget_report.py',
    str(PREVIOUS.relative_to(ROOT)),
    'wide_transfer/guarded-native-requirements.txt',
)
ARM_SETTINGS = dict(REFERENCE=learner.REFERENCE, COLD=learner.SCREEN, WARM=learner.MATCHED,
                    PRIMARY=learner.PRIMARY, ARMS=ARMS)
ROUTES = dict(original.ROUTES, schedule=learner.TAG)
harness = runner.harness
study = sys.modules[__name__]


def panel(family):
    return wave if family == wave.tasks.WAVE else heldout


def regimes(family):
    return panel(family).regimes(family)


def ceiling(family, law):
    return panel(family).ceiling(family, law)


def manifest():
    previous_lock, disclosed_lock = heldout.lock(), wave.lock()
    proof = read_json(PREVIOUS)
    if (proof['registration'] != previous_lock or proof['shards'] != 240 or proof['matched_draws'] != 15360
            or proof['histories'] != proof['byte_exact']):
        raise ValueError('authenticate the preceding result before freezing its disclosed follow-up')
    return dict(heldout=previous_lock, wave=disclosed_lock, sources={name: file_hash(ROOT / name) for name in SOURCES})


def lock():
    if read_json(LOCK) != manifest():
        raise ValueError('the registered evidence allocation comparison changed')
    return file_hash(LOCK)


def matrix(shards=SHARDS):
    lock()
    return [dict(task=family, law=law, shard=shard) for family in FAMILIES
            for law, shard in product(regimes(family), range(shards))]


def roster(family, law, shard, engineering=False):
    if family not in FAMILIES or law not in regimes(family) or not 0 <= shard < SHARDS:
        raise ValueError('select a registered family, law and shard')
    draws = (ENGINEERING,) if engineering else DRAWS[shard::SHARDS]
    return [(family, law, draw) for draw in draws]


def compare(identity):
    outcomes, shared = {}, None
    for arm in ARMS:
        row = learner.evaluate(panel(identity[0]), identity, arm, namespace=NAMESPACE)
        trace, = row.pop('arms').values()
        if shared is not None and row != shared:
            raise ValueError('keep the environmental draw and checkpoints fixed across the four treatments')
        outcomes[arm], shared = trace, row
    return dict(shared, arms=outcomes)


def evaluate_case(_design_name, identity):
    return compare(identity)


def cell(rows, arm):
    design = import_module(__name__)
    with patch.multiple(previous, ARMS=ARMS, ARM_SETTINGS=ARM_SETTINGS, ROUTES=ROUTES, EVENT=learner.MATCHED):
        result = previous.cell(design, rows, arm)
    if result['family'] == REFUSAL:
        return result
    logs = [row['arms'][arm]['return_map_evidence'] for row in rows]
    result.update(map_fit_charge=mean(trace['map_charge'] for trace in logs),
                  map_fit_resets=sum(trace['map_trials'] for trace in logs),
                  early_stop_draws=sum(trace['stopped'] > 0 for trace in logs),
                  schedule_proposals=sum(trace['schedule_proposals'] for trace in logs),
                  schedule_charge=mean(trace['schedule_charge'] for trace in logs),
                  early_lift_vs_matched=lift(rows, arm, learner.MATCHED, 'early'),
                  sampled_lift_vs_matched=lift(rows, arm, learner.MATCHED, 'sampled'),
                  final_lift_vs_matched=lift(rows, arm, learner.MATCHED, 'final'),
                  cumulative_lift_vs_matched=lift(rows, arm, learner.MATCHED, 'cumulative'))
    return result


def verdict(cells):
    expected = {(family, law, arm) for family in FAMILIES for law in regimes(family) for arm in ARMS}
    indexed = {(row['family'], row['law'], row['arm']): row for row in cells}
    if set(indexed) != expected or len(indexed) != len(cells):
        raise ValueError('each registered condition and arm must occur exactly once')
    primary = [row for row in cells if row['arm'] == learner.PRIMARY and row['family'] in NOMINATIONS]
    ordinary = [row for row in primary if row['law'] in REGIMES]
    adverse = [row for row in primary if row['law'] not in REGIMES]
    nominees = [row for row in ordinary if row['law'] == NOMINATIONS[row['family']]]
    reference_charge = sum(indexed[STACK, law, learner.REFERENCE]['map_fit_charge'] for law in REGIMES)
    redirected = [row for row in ordinary if row['family'] == STACK]
    map_charge = sum(row['map_fit_charge'] for row in redirected)
    full_charge = map_charge + sum(row['schedule_charge'] for row in redirected)
    positive = [row['family'] for row in nominees if row['schedule_final_active'] >= .25*row['draws']
                and min(row['sampled_lift_vs_matched'], row['final_lift_vs_matched'],
                        row['cumulative_lift_vs_matched']) >= .05]
    gates = dict(
        early_joint_80=all(row['early_joint_80'] for row in nominees),
        late_joint_80=all(row['sampled_joint_80'] and row['final_joint_80'] for row in ordinary),
        saved_probe_budget=reference_charge > 0. and map_charge <= .50*reference_charge and full_charge <= .85*reference_charge,
        schedule_transfer=len(positive) >= 2,
        preservation=all(min(row['sampled_lift'], row['final_lift'], row['cumulative_lift']) >= -.05 for row in ordinary),
        harm=all(row['unconditional_upper'] <= .05 and
                 (row['conditional_upper'] is None or row['conditional_upper'] <= .05) for row in primary),
        adverse_decline=all(row['adverse_active_upper'] <= .05 for row in adverse),
        stationary_alarm=all(row['alarm_upper'] <= .05 for row in ordinary if row['law'] == 'stationary'),
        scope=all(row['scope_failures'] == row['paid_losses'] == 0 for row in primary),
        refusal=all(row['refused'] == row['draws'] for row in cells if row['family'] == REFUSAL),
    )
    return dict(gates=gates, passed=all(gates.values()), supported_schedule_families=positive,
                stack_mean_map_charge_total=map_charge, stack_mean_fit_charge_total=full_charge,
                stack_mean_full_map_charge_total=reference_charge,
                early_joint_80=sum(row['early_joint_80'] for row in nominees),
                early_joint_90=sum(row['early_joint_90'] for row in nominees),
                late_joint_80=sum(row['sampled_joint_80'] and row['final_joint_80'] for row in ordinary),
                late_joint_90=sum(row['sampled_joint_90'] and row['final_joint_90'] for row in ordinary))


def registration(design):
    trial = SimpleNamespace(FAMILIES={name: SimpleNamespace(MEMORY_FAMILY=name) for name in FAMILIES},
                            ARMS=ARMS, matrix=matrix, case=compare)
    return patch.multiple(harness, SHARDS=SHARDS, trial=trial, seal=design.lock, roster=roster, cell=cell, verdict=verdict)


if __name__ == '__main__':
    with patch.object(runner, 'registration', registration):
        runner.main()
