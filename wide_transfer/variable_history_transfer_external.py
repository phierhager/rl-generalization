"""Register the worlds chosen after the authenticated variable-history seal."""

import argparse
from importlib import import_module
from itertools import product
from pathlib import Path
from unittest.mock import patch

from confirmatory.study import file_hash, read_json, write_csv
from wide_transfer import evidence_selected_qualification as witnesses
from wide_transfer import public_cue_transfer_external_panel as template
from wide_transfer import variable_history_transfer_external_tasks as tasks
from wide_transfer import variable_history_transfer_runner as study
from wide_transfer import verify_variable_history_transfer as frozen
from wide_transfer.envelope_panel import Family, OUTSIDE
from wide_transfer.verify import ROOT


TASKS, NOMINATIONS, REFUSAL = tasks.TASKS, tasks.NOMINATIONS, tasks.REFUSAL
FAMILIES = {name: Family(model.horizon, model.baseline, name != REFUSAL) for name, model in TASKS.items()}
BASE = 'variable-history-transfer-external'
DEVELOPMENT_SEAL = study.harness.seal
LOCK = ROOT / f'wide_transfer/{BASE}-lock.json'
RECEIPT = ROOT / f'wide_transfer/{BASE}-seal-receipt.json'
EXPECTED_SEAL = dict(artifact=16847477024, commit='3974d6da3734bfcbd1a8a4f2644927db96428ff0',
                     learner='b3674dcddd4d1894535529cf1c7833f6c983b2dd979341c7764abbe6f0c0ee4c',
                     payload_sha256='f375178fc9d6c1f26e7daba6dd08ab2d98a68e88341a12f920961f03f43b49c9',
                     replays=27, run=49471389366,
                     sha256='9170292412ac15b2211527160364c9bb9a6147596befd1ef3a95e7c91632cf2a')
SOURCES = (
    'WIDE_TRANSFER_VARIABLE_HISTORY_EXTERNAL.md',
    '.github/workflows/wide-transfer-variable-history-external.yml',
    'wide_transfer/variable_history_transfer_external.py',
    'wide_transfer/variable_history_transfer_external_tasks.py',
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
    if read_json(RECEIPT) != EXPECTED_SEAL or EXPECTED_SEAL['learner'] != learner:
        raise ValueError('authenticate the hosted learner before registering any new families')
    return dict(learner=learner, sources={name: file_hash(ROOT / name) for name in SOURCES})


def lock():
    if read_json(LOCK) != manifest():
        raise ValueError('the learner, selected task, or preflight evidence changed')
    return file_hash(LOCK)


def matrix(shards=study.SHARDS):
    lock()
    return [dict(task=family, law=law, shard=shard) for family in FAMILIES
            for law, shard in product(regimes(family), range(shards))]


def roster(family, law, shard, engineering=False):
    if family not in FAMILIES or law not in regimes(family) or not 0 <= shard < study.SHARDS:
        raise ValueError('choose a registered external law and shard')
    draws = (study.ENGINEERING,) if engineering else study.DRAWS[shard::study.SHARDS]
    return [(family, law, draw) for draw in draws]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--headroom', required=True, type=Path)
    args = parser.parse_args()
    with patch.multiple(template, TASKS=TASKS, FAMILIES=FAMILIES):
        template.check_protection()
    write_csv(args.headroom, witnesses.headroom(import_module(__spec__.name)))


if __name__ == '__main__':
    main()
