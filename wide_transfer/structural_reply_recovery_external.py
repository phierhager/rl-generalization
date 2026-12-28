"""Register the structural recovery panel after authenticating the hosted seal."""

import argparse
from importlib import import_module
from itertools import product
from pathlib import Path
from unittest.mock import patch

from confirmatory.study import file_hash, read_json, write_csv
from wide_transfer import structural_reply_recovery_external_tasks as tasks
from wide_transfer import structural_reply_recovery_runner as study
from wide_transfer import evidence_selected_qualification as witnesses
from wide_transfer import public_cue_transfer_external_panel as template
from wide_transfer import verify_structural_reply_recovery as frozen
from wide_transfer.envelope_panel import Family, OUTSIDE
from wide_transfer.verify import ROOT


BASE = 'structural-reply-recovery-external'
TASKS, NOMINATIONS, REFUSAL = tasks.TASKS, tasks.NOMINATIONS, tasks.REFUSAL
FAMILIES = {name: Family(task.horizon, task.baseline, name != REFUSAL) for name, task in TASKS.items()}
LOCK = ROOT / f'wide_transfer/{BASE}-lock.json'
RECEIPT = ROOT / f'wide_transfer/{BASE}-seal-receipt.json'
EXPECTED_SEAL = {'artifact': 16918518309,
 'commit': '2e76bbc396971871cc00bea960f16efa97ea5b40',
 'learner': 'dade7f54758476fa49b170b3342002c25e23c1d62eccf9d96379e8862450be7f',
 'payload_sha256': '0ed107879dbfba902f960731fcd4a368703b6a8ad45664b95376f25bf6ed9ea8',
 'replays': 92,
 'run': 49622736261,
 'sha256': 'e2c1a3ab53686cdc62c121fc29aa5d7c35162168c6626bb3030b1a955a35b157'}

SOURCES = (
    'WIDE_TRANSFER_STRUCTURAL_REPLY_RECOVERY_EXTERNAL.md', '.github/workflows/wide-transfer-structural-reply-recovery-external.yml',
    'wide_transfer/structural_reply_recovery_external.py', 'wide_transfer/structural_reply_recovery_external_tasks.py',
    'wide_transfer/verify_structural_reply_recovery_external_report.py', f'wide_transfer/{BASE}-headroom.csv',
    f'wide_transfer/{BASE}-seal-receipt.json', f'wide_transfer/{BASE}-payout-check.csv',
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
    cli.add_argument('--payout-check', required=True, type=Path)
    args = cli.parse_args()
    with patch.multiple(template, TASKS=TASKS, FAMILIES=FAMILIES):
        template.check_protection()
    write_csv(args.headroom, witnesses.headroom(import_module(__spec__.name)))
    write_csv(args.payout_check, list(tasks.payout_check()))


if __name__ == '__main__':
    main()
