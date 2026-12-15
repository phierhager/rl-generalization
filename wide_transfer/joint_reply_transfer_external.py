"""Register the new task roster after authenticating the hosted joint-reply seal."""

import argparse
from importlib import import_module
from itertools import product
from pathlib import Path
from unittest.mock import patch

from confirmatory.study import file_hash, read_json, write_csv
from wide_transfer import evidence_selected_qualification as witnesses
from wide_transfer import joint_reply_transfer_external_tasks as tasks
from wide_transfer import joint_reply_transfer_runner as study
from wide_transfer import public_cue_transfer_external_panel as template
from wide_transfer import verify_joint_reply_transfer as frozen
from wide_transfer.envelope_panel import Family, OUTSIDE
from wide_transfer.verify import ROOT


BASE = 'joint-reply-transfer-external'
TASKS, NOMINATIONS, REFUSAL = tasks.TASKS, tasks.NOMINATIONS, tasks.REFUSAL
FAMILIES = {name: Family(task.horizon, task.baseline, name != REFUSAL) for name, task in TASKS.items()}
LOCK = ROOT / f'wide_transfer/{BASE}-lock.json'
RECEIPT = ROOT / f'wide_transfer/{BASE}-seal-receipt.json'
EXPECTED_SEAL = {
    'artifact': 16892051935,
    'commit': '64b3c720f8d516792f5ca577455ea635c2cc2fd5',
    'learner': '6cd15c76e8ed38c5421c9d63f38b5017cadce4b1d7f9e0fa06c26b2654ab89b0',
    'payload_sha256': '8edf9d791ffd75d82be494a6d051bb5829e193f960d1f8cf728f75d4738296f1',
    'replays': 30,
    'run': 49563840630,
    'sha256': 'b7283856def5260136ad0de0770eaba67260ce02c79256e86c90ec6576e05609',
}
SOURCES = (
    'WIDE_TRANSFER_JOINT_REPLY_EXTERNAL.md', '.github/workflows/wide-transfer-joint-reply-transfer-external.yml',
    'wide_transfer/joint_reply_transfer_external.py', 'wide_transfer/joint_reply_transfer_external_tasks.py',
    'wide_transfer/verify_joint_reply_transfer_external_report.py', f'wide_transfer/{BASE}-headroom.csv',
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
        raise ValueError('authenticate the hosted learner seal before freezing this task roster')
    return dict(learner=learner, sources={name: file_hash(ROOT / name) for name in SOURCES})


def lock():
    if read_json(LOCK) != manifest():
        raise ValueError('the frozen learner, external roster or qualification evidence changed')
    return file_hash(LOCK)


def matrix(shards=study.SHARDS):
    lock()
    return [dict(task=family, law=law, shard=shard) for family in FAMILIES
            for law, shard in product(regimes(family), range(shards))]


def roster(family, law, shard, engineering=False):
    if family not in FAMILIES or law not in regimes(family) or not 0 <= shard < study.SHARDS:
        raise ValueError('choose a registered family, law, and shard')
    draws = (study.ENGINEERING,) if engineering else study.DRAWS[shard::study.SHARDS]
    return [(family, law, draw) for draw in draws]


def main():
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument('--headroom', required=True, type=Path)
    args = cli.parse_args()
    with patch.multiple(template, TASKS=TASKS, FAMILIES=FAMILIES):
        template.check_protection()
    write_csv(args.headroom, witnesses.headroom(import_module(__spec__.name)))


if __name__ == '__main__':
    main()
