"""Register four later-selected mechanisms under the sealed count procedure."""

import argparse
from importlib import import_module
from itertools import product
from pathlib import Path
from unittest.mock import patch

from confirmatory.study import file_hash, read_json, write_csv
from wide_transfer import evidence_selected_qualification as witnesses
from wide_transfer import public_cue_transfer_external_panel as previous
from wide_transfer import public_segment_count_evaluation as study
from wide_transfer import public_segment_count_external_tasks as tasks
from wide_transfer import verify_public_segment_count as frozen
from wide_transfer.envelope_panel import Family, OUTSIDE
from wide_transfer.verify import ROOT


TASKS, NOMINATIONS, REFUSAL = tasks.TASKS, tasks.NOMINATIONS, tasks.REFUSAL
FAMILIES = {name: Family(task.horizon, task.baseline, name != REFUSAL) for name, task in TASKS.items()}
BASE = 'public-segment-count-external'
RECEIPT = ROOT / f'wide_transfer/{BASE}-seal-receipt.json'
LOCK = ROOT / f'wide_transfer/{BASE}-lock.json'
SOURCES = (
    'WIDE_TRANSFER_SEGMENT_COUNT_EXTERNAL.md', '.github/workflows/wide-transfer-segment-count-external.yml',
    'wide_transfer/public_segment_count_external.py', 'wide_transfer/public_segment_count_external_tasks.py',
    f'wide_transfer/{BASE}-headroom.csv', f'wide_transfer/{BASE}-seal-receipt.json',
)
EXPECTED_SEAL = dict(run=49256442929, artifact=16735422455, replays=26,
                     sha256='3e98a5ab9d6f8147a9327176c5b10cc38090409699097cf3f02bd465ec41fb3e',
                     learner='ffdb73c68d40441f23b113dacb9d6dd566436b876b6e367fe405fab7bc01a266')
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
    learner = frozen.verify()
    if read_json(RECEIPT) != EXPECTED_SEAL or learner != EXPECTED_SEAL['learner']:
        raise ValueError('verify the learner seal before registering external families')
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
