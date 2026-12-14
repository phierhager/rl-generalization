"""Companion qualification of the sealed cue learner on spin relaxation."""

import argparse
from functools import partial
from importlib import import_module
from itertools import product
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

from confirmatory.study import file_hash, read_json, write_csv
from wide_transfer import evidence_selected_qualification as reference_study
from wide_transfer import public_cue_spin_task as spin
from wide_transfer import public_cue_transfer_evaluation as study
from wide_transfer import public_cue_transfer_external_panel as previous
from wide_transfer import verify_public_cue_transfer as frozen
from wide_transfer.envelope_panel import Family, OUTSIDE
from wide_transfer.panel import REGIMES
from wide_transfer.verify import ROOT


NAME, REFUSAL = spin.NAME, spin.REFUSAL
TASKS = dict.fromkeys((NAME, REFUSAL), spin.SpinRelaxation)
FAMILIES = {name: Family(task.horizon, task.baseline, name != REFUSAL) for name, task in TASKS.items()}
NOMINATION = 'observation'
DRAWS, ENGINEERING, SHARDS = tuple(range(2056000, 2056512)), 2055999, 4
ARMS, PRIMARY, harness = study.ARMS, study.PRIMARY, study.harness
PREFIX = 'public-cue-spin-external'
LOCK = ROOT / f'wide_transfer/{PREFIX}-lock.json'
SOURCES = (
    'WIDE_TRANSFER_PUBLIC_CUE_SPIN_EXTERNAL.md', '.github/workflows/wide-transfer-public-cue-spin-external.yml',
    'wide_transfer/public_cue_spin_task.py', 'wide_transfer/public_cue_spin_external.py',
    'wide_transfer/public_cue_spin_objective_information.py',
    f'wide_transfer/{PREFIX}-headroom.csv', 'wide_transfer/public_cue_transfer_external_tasks.py',
    'wide_transfer/public_cue_transfer_external_panel.py', 'wide_transfer/public-cue-transfer-external-seal-receipt.json',
)
reference, witness = previous.reference, previous.witness


def regimes(family):
    return reference_study.LAWS if family == NAME else OUTSIDE


class Episodes(previous.Episodes):
    def __init__(self, family, law, switch, seed):
        with patch.multiple(previous, TASKS=TASKS, FAMILIES=FAMILIES):
            super().__init__(family, law, switch, seed)


def ceiling(family, _law):
    return TASKS[family].ceiling


def manifest():
    learner = frozen.verify()
    if read_json(previous.RECEIPT) != previous.EXPECTED_SEAL or previous.EXPECTED_SEAL['learner'] != learner:
        raise ValueError('verify the existing learner seal before companion qualification')
    return dict(learner=learner, sources={name: file_hash(ROOT / name) for name in SOURCES})


def lock():
    if read_json(LOCK) != manifest():
        raise ValueError('the companion family or original sealed procedure changed')
    return file_hash(LOCK)


def matrix(shards=SHARDS):
    lock()
    return [dict(task=family, law=law, shard=shard) for family in FAMILIES
            for law, shard in product(regimes(family), range(shards))]


def roster(family, law, shard, engineering=False):
    if family not in FAMILIES or law not in regimes(family) or not 0 <= shard < SHARDS:
        raise ValueError('select a registered spin condition and shard')
    draws = (ENGINEERING,) if engineering else DRAWS[shard::SHARDS]
    return [(family, law, draw) for draw in draws]


def verdict(cells):
    expected = {(family, law, arm) for family in FAMILIES for law in regimes(family) for arm in ARMS}
    if len(cells) != len(expected) or {(row['family'], row['law'], row['arm']) for row in cells} != expected:
        raise ValueError('include each companion family, law and arm')
    primary = [row for row in cells if row['family'] == NAME and row['arm'] == PRIMARY]
    ordinary = [row for row in primary if row['law'] in REGIMES]
    adverse = [row for row in primary if row['law'] not in REGIMES]
    controls = [row for row in cells if row['family'] == REFUSAL]
    nominated, = [row for row in ordinary if row['law'] == NOMINATION]
    archive, = [row for row in cells if row['family'] == NAME and row['law'] == NOMINATION and row['arm'] == study.WARM]
    gates = dict(
        late_joint_80=all(row['sampled_joint_80'] and row['final_joint_80'] for row in ordinary),
        early_joint_80=nominated['early_joint_80'],
        early_lift=nominated['early_lift'] >= .10,
        cumulative_recovery=nominated['cumulative_lift'] >= .05,
        archive_lift=archive['warm_lift'] >= .05 and archive['cue_recertifications'] > 0,
        cumulative_preservation=all(row['cumulative_lift'] >= -.05 and row['sequence_drag'] >= -.05 for row in ordinary),
        late_preservation=all(row['final_lift'] >= -.05 and row['sequence_preservation'] >= -.05 for row in ordinary),
        harm=all(row['unconditional_upper'] <= .05 and
                 (row['conditional_upper'] is None or row['conditional_upper'] <= .05) for row in primary),
        adverse_decline=all(row['adverse_active_upper'] <= .05 for row in adverse),
        adversarial_detection=any(row['active_reduction'] >= .10 and row['adverse_active_upper'] <= .05 for row in adverse),
        stationary_alarm=all(row['alarm_upper'] <= .05 for row in ordinary if row['law'] == 'stationary'),
        scope=all(row['scope_failures'] == row['paid_losses'] == 0 for row in primary),
        refusal=all(row['refused'] == row['draws'] and row['refusal_upper'] <= .05 for row in controls),
    )
    return dict(gates=gates, passed=all(gates.values()),
                late_joint_80=sum(row['sampled_joint_80'] and row['final_joint_80'] for row in ordinary),
                late_joint_90=sum(row['sampled_joint_90'] and row['final_joint_90'] for row in ordinary),
                early_joint_80=int(nominated['early_joint_80']), early_joint_90=int(nominated['early_joint_90']))


TRIAL = SimpleNamespace(FAMILIES={name: SimpleNamespace(MEMORY_FAMILY=name) for name in FAMILIES}, ARMS=ARMS,
                        matrix=matrix, case=partial(study.evaluate_case, 'wide_transfer.public_cue_spin_external'))


def registration():
    design = import_module('wide_transfer.public_cue_spin_external')
    return patch.multiple(harness, SHARDS=SHARDS, trial=TRIAL, seal=lock, roster=roster,
                          cell=partial(study.cell, design), verdict=verdict)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    operations = parser.add_subparsers(dest='operation', required=True)
    headroom = operations.add_parser('headroom')
    headroom.add_argument('--output', type=Path, required=True)
    source = operations.add_parser('generate')
    source.add_argument('--family', required=True)
    source.add_argument('--law', required=True)
    source.add_argument('--shard', type=int, required=True)
    source.add_argument('--engineering', action='store_true')
    source.add_argument('--workers', type=int, default=2)
    source.add_argument('--output', type=Path, required=True)
    report = operations.add_parser('assemble')
    report.add_argument('--source', type=Path, required=True)
    report.add_argument('--output', type=Path, required=True)
    settings = vars(parser.parse_args())
    operation = settings.pop('operation')
    if operation == 'headroom':
        with patch.multiple(previous, TASKS=TASKS, FAMILIES=FAMILIES):
            previous.check_protection()
        output = settings['output']
        output.parent.mkdir(parents=True, exist_ok=True)
        write_csv(output, reference_study.headroom(import_module('wide_transfer.public_cue_spin_external')))
        return
    with registration():
        (harness.generate if operation == 'generate' else harness.assemble)(**settings)


if __name__ == '__main__':
    main()
