"""Register external families selected after the delayed-motion and joint-reply seal."""

import argparse
from importlib import import_module
from itertools import product
from pathlib import Path
from unittest.mock import patch

from confirmatory.study import file_hash, read_json, write_csv
from wide_transfer import delayed_joint_reply_external_runner as study
from wide_transfer import delayed_joint_reply_external_tasks as tasks
from wide_transfer import evidence_selected_qualification as witnesses
from wide_transfer import public_cue_transfer_external_panel as previous
from wide_transfer import verify_delayed_joint_reply_portfolio as frozen
from wide_transfer.envelope_panel import Family, OUTSIDE
from wide_transfer.verify import ROOT


TASKS, NOMINATIONS, REFUSAL = tasks.TASKS, tasks.NOMINATIONS, tasks.REFUSAL
FAMILIES = {family: Family(task.horizon, task.baseline, family != REFUSAL) for family, task in TASKS.items()}
DEVELOPMENT_SEAL = study.harness.seal
BASE = 'delayed-joint-reply-external'
RECEIPT = ROOT / f'wide_transfer/{BASE}-seal-receipt.json'
LOCK = ROOT / f'wide_transfer/{BASE}-lock.json'
SOURCES = (
    'WIDE_TRANSFER_DELAYED_JOINT_REPLY_EXTERNAL.md',
    '.github/workflows/wide-transfer-delayed-joint-reply-external.yml',
    'wide_transfer/delayed_joint_reply_external.py',
    'wide_transfer/delayed_joint_reply_external_tasks.py',
    f'wide_transfer/{BASE}-headroom.csv', f'wide_transfer/{BASE}-seal-receipt.json',
    'wide_transfer/guarded-native-requirements.txt',
)
EXPECTED_SEAL = dict(artifact=16837916997, run=49450620550, replays=25,
                     commit='112be2ed9f5a71f915c9e2463e8800b65266a9bc',
                     learner='7b3826c7d6211e2c8d53d8d62861b1b8a621167a895ea084653286c5d61ef985',
                     sha256='6f5af95c5507e7763b26b6aa355ecd1b3901190e7958290ed9eba0c5396d3490')
reference, witness = previous.reference, previous.witness


class Episodes(previous.Episodes):
    def __init__(self, family, law, switch, seed):
        with patch.multiple(previous, TASKS=TASKS, FAMILIES=FAMILIES):
            super().__init__(family, law, switch, seed)


def regimes(family):
    return witnesses.LAWS if FAMILIES[family].qualified else OUTSIDE


def ceiling(family, _law):
    return TASKS[family].ceiling


def manifest():
    with patch.object(study.harness, 'seal', DEVELOPMENT_SEAL):
        learner = frozen.verify()
    if read_json(RECEIPT) != EXPECTED_SEAL or learner != EXPECTED_SEAL['learner']:
        raise ValueError('authenticate the original hosted learner seal before selecting the scientific panel')
    return dict(learner=learner, sources={name: file_hash(ROOT / name) for name in SOURCES})


def lock():
    if read_json(LOCK) != manifest():
        raise ValueError('the registered tasks or witness evidence changed')
    return file_hash(LOCK)


def matrix(shards=study.SHARDS):
    lock()
    return [dict(task=family, law=law, shard=shard) for family in FAMILIES
            for law, shard in product(regimes(family), range(shards))]


def roster(family, law, shard, engineering=False):
    if family not in FAMILIES or law not in regimes(family) or not 0 <= shard < study.SHARDS:
        raise ValueError('choose a registered family, law and shard')
    draws = (study.ENGINEERING,) if engineering else study.DRAWS[shard::study.SHARDS]
    return [(family, law, draw) for draw in draws]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    operations = parser.add_subparsers(dest='operation', required=True)
    headroom = operations.add_parser('headroom')
    headroom.add_argument('--output', type=Path, required=True)
    args = parser.parse_args()
    design = import_module(__spec__.name)
    tasks.check_history_requirement()
    with patch.multiple(previous, TASKS=TASKS, FAMILIES=FAMILIES):
        previous.check_protection()
    args.output.parent.mkdir(parents=True, exist_ok=True)
    write_csv(args.output, witnesses.headroom(design))


if __name__ == '__main__':
    main()
