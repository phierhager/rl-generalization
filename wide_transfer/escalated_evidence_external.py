"""Register four held-out mechanisms against the authenticated escalating evidence learner."""

import argparse
from importlib import import_module
from itertools import product
from pathlib import Path
from unittest.mock import patch

from confirmatory.study import file_hash, read_json, write_csv
from wide_transfer import evidence_selected_qualification as witnesses
from wide_transfer import escalated_evidence_evaluation as study
from wide_transfer import escalated_evidence_external_tasks as tasks
from wide_transfer import public_cue_transfer_external_panel as previous
from wide_transfer import verify_escalated_evidence as frozen
from wide_transfer.envelope_panel import Family, OUTSIDE
from wide_transfer.verify import ROOT


TASKS, NOMINATIONS, REFUSAL = tasks.TASKS, tasks.NOMINATIONS, tasks.REFUSAL
FAMILIES = {name: Family(task.horizon, task.baseline, name != REFUSAL) for name, task in TASKS.items()}
BASE = 'escalated-evidence-external'
RECEIPT = ROOT / f'wide_transfer/{BASE}-seal-receipt.json'
LOCK = ROOT / f'wide_transfer/{BASE}-lock.json'
SOURCES = (
    'WIDE_TRANSFER_ESCALATED_EVIDENCE_EXTERNAL.md', '.github/workflows/wide-transfer-escalated-evidence-external.yml',
    'wide_transfer/escalated_evidence_external.py', 'wide_transfer/escalated_evidence_external_tasks.py',
    f'wide_transfer/{BASE}-headroom.csv', f'wide_transfer/{BASE}-seal-receipt.json',
    'wide_transfer/guarded-native-requirements.txt',
)
EXPECTED_SEAL = dict(artifact=16806995661, replays=51, run=49385557168,
                     learner='42bfcc97f91996719ac2e6b61702966b5ae2b854d30302c79d3b3e54e1e937e8',
                     sha256='a51719709ddbed7bd146ff5b4836aa4b1979d09bb2d6bf8b83d432e67775e222')
reference, witness = previous.reference, previous.witness


class Episodes(previous.Episodes):
    def __init__(self, family, law, switch, seed):
        with patch.multiple(previous, TASKS=TASKS, FAMILIES=FAMILIES):
            super().__init__(family, law, switch, seed)


def regimes(family):
    return witnesses.LAWS if FAMILIES[family].qualified else OUTSIDE


def ceiling(family, _law):
    return TASKS[family].ceiling


def check_history_requirement():
    tasks.check_history_requirement()


def manifest():
    learner = frozen.verify()
    if read_json(RECEIPT) != EXPECTED_SEAL or learner != EXPECTED_SEAL['learner']:
        raise ValueError('verify the escalating evidence learner seal before registering external families')
    return dict(learner=learner, sources={name: file_hash(ROOT / name) for name in SOURCES})


def lock():
    if read_json(LOCK) != manifest():
        raise ValueError('the registered families or protected witness evidence changed')
    return file_hash(LOCK)


def matrix(shards=study.SHARDS):
    lock()
    return [dict(task=family, law=law, shard=shard) for family in FAMILIES
            for law, shard in product(regimes(family), range(shards))]


def roster(family, law, shard, engineering=False):
    if family not in FAMILIES or law not in regimes(family) or not 0 <= shard < study.SHARDS:
        raise ValueError('select a registered family, law and source shard')
    draws = (study.ENGINEERING,) if engineering else study.DRAWS[shard::study.SHARDS]
    return [(family, law, draw) for draw in draws]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    operations = parser.add_subparsers(dest='operation', required=True)
    engineering = operations.add_parser('headroom')
    engineering.add_argument('--output', type=Path, required=True)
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
    design = import_module(__spec__.name)
    if operation == 'headroom':
        check_history_requirement()
        with patch.multiple(previous, TASKS=TASKS, FAMILIES=FAMILIES):
            previous.check_protection()
        output = settings['output']
        output.parent.mkdir(parents=True, exist_ok=True)
        write_csv(output, witnesses.headroom(design))
        return
    with study.registration(design):
        (study.harness.generate if operation == 'generate' else study.harness.assemble)(**settings)


if __name__ == '__main__':
    main()
