"""Register the external excitation panel after authenticating the hosted learner seal."""

import argparse
from functools import cache
from importlib import import_module
from itertools import product
from pathlib import Path
from unittest.mock import patch

from confirmatory.study import file_hash, read_json, write_csv
from wide_transfer import evidence_selected_qualification as witnesses
from wide_transfer import protected_excitation_external_tasks as tasks
from wide_transfer import protected_excitation_transfer_runner as study
from wide_transfer import public_cue_transfer_external_panel as template
from wide_transfer import verify_protected_excitation as frozen
from wide_transfer.envelope_panel import Family, OUTSIDE
from wide_transfer.verify import ROOT


BASE = 'protected-excitation-external'
TASKS, NOMINATIONS, REFUSAL = tasks.TASKS, tasks.NOMINATIONS, tasks.REFUSAL
FAMILIES = {name: Family(task.horizon, task.baseline, name != REFUSAL) for name, task in TASKS.items()}
LOCK = ROOT / f'wide_transfer/{BASE}-lock.json'
RECEIPT = ROOT / f'wide_transfer/{BASE}-seal-receipt.json'
EXPECTED_SEAL = {"artifact": 16923688445, "commit": "e0988094879c3af8e1b2aa9e4bdc381dd5200026", "learner": "95dca77cce59d586650031394b802bff960c744c8168028afc4a337bb0e69c6a", "payload_sha256": "506ac5b6766e738a8b0bdb2722a122a970a0e10f252dd6c6b8afabdfd5f6c3dc", "replays": 102, "run": 49635141444, "sha256": "1437217f956ea91cd560aacc90a3468cc1476b39eeffa424a2fd01e6a03bb8a3"}
SOURCES = (
    'WIDE_TRANSFER_PROTECTED_EXCITATION_EXTERNAL.md',
    '.github/workflows/wide-transfer-protected-excitation-external.yml',
    'wide_transfer/protected_excitation_external.py',
    'wide_transfer/protected_excitation_external_tasks.py',
    'wide_transfer/verify_protected_excitation_external_report.py',
    f'wide_transfer/{BASE}-headroom.csv',
    f'wide_transfer/{BASE}-payout-check.csv',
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
        raise ValueError('authenticate the hosted learner before registering an external roster')
    return dict(learner=learner, sources={name: file_hash(ROOT / name) for name in SOURCES})


@cache
def lock():
    if read_json(LOCK) != manifest():
        raise ValueError('the sealed learner, task roster, or registration changed')
    return file_hash(LOCK)


def matrix(shards=study.SHARDS):
    lock()
    return [dict(task=family, law=law, shard=shard) for family in FAMILIES
            for law, shard in product(regimes(family), range(shards))]


def roster(family, law, shard, engineering=False):
    if family not in FAMILIES or law not in regimes(family) or not 0 <= shard < study.SHARDS:
        raise ValueError('use the registered task, law and shard')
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
