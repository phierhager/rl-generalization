"""Register mechanisms selected after authenticating the hosted public-history seal."""

import argparse
from importlib import import_module
from itertools import product
from pathlib import Path
from unittest.mock import patch

from confirmatory.study import file_hash, read_json, write_csv
from wide_transfer import evidence_selected_qualification as witnesses
from wide_transfer import public_cue_transfer_external_panel as previous
from wide_transfer import public_history_reuse_external_runner as study
from wide_transfer import public_history_reuse_external_tasks as tasks
from wide_transfer import verify_public_history_reuse as frozen
from wide_transfer.envelope_panel import Family, OUTSIDE
from wide_transfer.verify import ROOT


TASKS, NOMINATIONS, REFUSAL = tasks.TASKS, tasks.NOMINATIONS, tasks.REFUSAL
FAMILIES = {name: Family(task.horizon, task.baseline, name != REFUSAL) for name, task in TASKS.items()}
BASE = 'public-history-reuse-external'
DEVELOPMENT_SEAL = study.harness.seal
LOCK = ROOT / f'wide_transfer/{BASE}-lock.json'
RECEIPT = ROOT / f'wide_transfer/{BASE}-seal-receipt.json'
SOURCES = (
    'WIDE_TRANSFER_PUBLIC_HISTORY_REUSE_EXTERNAL.md',
    '.github/workflows/wide-transfer-public-history-reuse-external.yml',
    'wide_transfer/public_history_reuse_external.py',
    'wide_transfer/public_history_reuse_external_tasks.py',
    f'wide_transfer/{BASE}-headroom.csv', f'wide_transfer/{BASE}-seal-receipt.json',
)
EXPECTED_SEAL = dict(learner='2eaef86e7f2a6a02d7b505e071d599bdcf151adf4b88bad3238c067f080703a3',
                     sha256='df3be89e1b546daea82db5dd8b05a80b0b5bbcd0ffd7c3da6bf03d192581bbc0',
                     replays=28, run=49463248966, artifact=16843149231,
                     commit='5ac63836279c297924aea144c6ce4cb4e0dcc6c3')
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
        raise ValueError('authenticate the hosted learner before selecting external mechanisms')
    return dict(learner=learner, sources={name: file_hash(ROOT / name) for name in SOURCES})


def lock():
    if read_json(LOCK) != manifest():
        raise ValueError('the registered learner, task or evidence changed')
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
    parser.add_argument('--headroom', type=Path, required=True)
    args = parser.parse_args()
    tasks.validate_mechanisms()
    with patch.multiple(previous, TASKS=TASKS, FAMILIES=FAMILIES):
        previous.check_protection()
    design = import_module(__spec__.name)
    write_csv(args.headroom, witnesses.headroom(design))


if __name__ == '__main__':
    main()
