"""Register the complete-program panel after authenticating the hosted seal."""

import argparse
from importlib import import_module
from itertools import product
from pathlib import Path
from unittest.mock import patch

from confirmatory.study import file_hash, read_json, write_csv
from wide_transfer import commitment_slot_transfer_external_tasks as tasks
from wide_transfer import commitment_slot_transfer_runner as study
from wide_transfer import evidence_selected_qualification as witnesses
from wide_transfer import public_cue_transfer_external_panel as template
from wide_transfer import verify_commitment_slot_transfer as frozen
from wide_transfer.envelope_panel import Family, OUTSIDE
from wide_transfer.verify import ROOT


BASE = 'commitment-slot-transfer-external'
TASKS, NOMINATIONS, REFUSAL = tasks.TASKS, tasks.NOMINATIONS, tasks.REFUSAL
FAMILIES = {name: Family(task.horizon, task.baseline, name != REFUSAL) for name, task in TASKS.items()}
LOCK = ROOT / f'wide_transfer/{BASE}-lock.json'
RECEIPT = ROOT / f'wide_transfer/{BASE}-seal-receipt.json'
EXPECTED_SEAL = {
    'artifact': 16896289082,
    'commit': '4eb07eb3e44d6a5ed50542ff8aa44758f93f1969',
    'learner': '17bcb88771b70dea48ebb0309b1df9ad8943ff4727fd61fc3d9bed55092c939f',
    'payload_sha256': '057f7de019aa690fd6496ed1c8958722b5e05055995497684daa14241aa49280',
    'replays': 58,
    'run': 49575305508,
    'sha256': 'f9b60f4e1938d20c209b8e69bcde3c90ab07ac8367c3311085262f92cdc2f033',
}
SOURCES = (
    'WIDE_TRANSFER_COMMITMENT_SLOT_EXTERNAL.md', '.github/workflows/wide-transfer-commitment-slot-external.yml',
    'wide_transfer/commitment_slot_transfer_external.py', 'wide_transfer/commitment_slot_transfer_external_tasks.py',
    'wide_transfer/verify_commitment_slot_transfer_external_report.py', f'wide_transfer/{BASE}-headroom.csv',
    f'wide_transfer/{BASE}-seal-receipt.json',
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
    learner = frozen.verify()
    if read_json(RECEIPT) != EXPECTED_SEAL or learner != EXPECTED_SEAL['learner']:
        raise ValueError('authenticate the learner seal before registering the external roster')
    return dict(learner=learner, sources={name: file_hash(ROOT / name) for name in SOURCES})


def lock():
    if read_json(LOCK) != manifest():
        raise ValueError('the sealed learner, environments or registration changed')
    return file_hash(LOCK)


def matrix(shards=study.SHARDS):
    lock()
    return [dict(task=family, law=law, shard=shard) for family in FAMILIES
            for law, shard in product(regimes(family), range(shards))]


def roster(family, law, shard, engineering=False):
    if family not in FAMILIES or law not in regimes(family) or not 0 <= shard < study.SHARDS:
        raise ValueError('use the registered family, law and shard')
    selected = (study.ENGINEERING,) if engineering else study.DRAWS[shard::study.SHARDS]
    return [(family, law, draw) for draw in selected]


def main():
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument('--headroom', required=True, type=Path)
    args = cli.parse_args()
    with patch.multiple(template, TASKS=TASKS, FAMILIES=FAMILIES):
        template.check_protection()
    write_csv(args.headroom, witnesses.headroom(import_module(__spec__.name)))


if __name__ == '__main__':
    main()
