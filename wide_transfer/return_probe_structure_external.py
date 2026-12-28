"""Register the external assessment against its authenticated preselection learner."""

import argparse
from importlib import import_module
from itertools import product
from pathlib import Path
from unittest.mock import patch

from confirmatory.study import file_hash, read_json, write_csv
from wide_transfer import evidence_selected_qualification as witnesses
from wide_transfer import public_cue_transfer_external_panel as template
from wide_transfer import return_probe_structure_external_tasks as tasks
from wide_transfer import return_probe_structure_transfer_runner as study
from wide_transfer import verify_return_probe_structure_transfer as frozen
from wide_transfer.envelope_panel import Family, OUTSIDE
from wide_transfer.verify import ROOT


BASE = 'return-probe-structure-external'
TASKS, NOMINATIONS, REFUSAL = tasks.TASKS, tasks.NOMINATIONS, tasks.REFUSAL
FAMILIES = {name: Family(task.horizon, task.baseline, name != REFUSAL) for name, task in TASKS.items()}
LOCK = ROOT / f'wide_transfer/{BASE}-lock.json'
RECEIPT = ROOT / f'wide_transfer/{BASE}-seal-receipt.json'
SEAL_RUN, SEAL_COMMIT = 49526833523, 'cfbcbdc5e17932c86b61b06731e321cf13084423'
LEARNER_LOCK = 'd13c087376f3bc2ab234952f1c7d7f39d5c29362954be1d678839e98c5cdb893'
DEVELOPMENT_SEAL = study.harness.seal
SOURCES = (
    'WIDE_TRANSFER_RETURN_PROBE_STRUCTURE_EXTERNAL.md',
    '.github/workflows/wide-transfer-return-probe-structure-external.yml',
    'wide_transfer/return_probe_structure_external.py',
    'wide_transfer/return_probe_structure_external_tasks.py',
    'wide_transfer/verify_return_probe_structure_external_report.py',
    f'wide_transfer/{BASE}-headroom.csv', f'wide_transfer/{BASE}-seal-receipt.json',
)
reference, witness = template.reference, template.witness


class Episodes(template.Episodes):
    def __init__(self, family, law, switch, seed):
        with patch.multiple(template, TASKS=TASKS, FAMILIES=FAMILIES):
            super().__init__(family, law, switch, seed)


def regimes(family):
    return witnesses.LAWS if FAMILIES[family].qualified else OUTSIDE


def ceiling(family, _law):
    return TASKS[family].ceiling


def manifest():
    with patch.object(study.harness, 'seal', DEVELOPMENT_SEAL):
        learner = frozen.verify()
    receipt = read_json(RECEIPT)
    if (learner != LEARNER_LOCK or receipt['learner'] != learner or receipt['run'] != SEAL_RUN
            or receipt['commit'] != SEAL_COMMIT or receipt['replays'] != len(frozen.CASES)
            or not receipt['artifact'] or len(receipt['sha256']) != 64 or len(receipt['payload_sha256']) != 64):
        raise ValueError('require the authenticated hosted learner receipt before registering families')
    return dict(learner=learner, sources={name: file_hash(ROOT / name) for name in SOURCES})


def lock():
    if read_json(LOCK) != manifest():
        raise ValueError('the registered families or frozen learner changed')
    return file_hash(LOCK)


def matrix(shards=study.SHARDS):
    lock()
    return [dict(task=family, law=law, shard=shard) for family in FAMILIES
            for law, shard in product(regimes(family), range(shards))]


def roster(family, law, shard, engineering=False):
    if family not in FAMILIES or law not in regimes(family) or not 0 <= shard < study.SHARDS:
        raise ValueError('select an unchanged registered family, law and shard')
    draws = (study.ENGINEERING,) if engineering else study.DRAWS[shard::study.SHARDS]
    return [(family, law, draw) for draw in draws]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--headroom', type=Path, required=True)
    args = parser.parse_args()
    with patch.multiple(template, TASKS=TASKS, FAMILIES=FAMILIES):
        template.check_protection()
    write_csv(args.headroom, witnesses.headroom(import_module(__spec__.name)))


if __name__ == '__main__':
    main()
