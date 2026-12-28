"""Register the coherent-event holdout after verifying the hosted learner seal."""

import argparse
from importlib import import_module
from itertools import product
from pathlib import Path
from unittest.mock import patch

from confirmatory.study import file_hash, read_json, write_csv
from wide_transfer import coherent_event_transfer_external_tasks as tasks
from wide_transfer import coherent_event_transfer_runner as study
from wide_transfer import evidence_selected_qualification as witnesses
from wide_transfer import public_cue_transfer_external_panel as template
from wide_transfer import verify_coherent_event_transfer as frozen
from wide_transfer.envelope_panel import Family, OUTSIDE
from wide_transfer.verify import ROOT


TASKS, NOMINATIONS, REFUSAL = tasks.TASKS, tasks.NOMINATIONS, tasks.REFUSAL
FAMILIES = {key: Family(task.horizon, task.baseline, key != REFUSAL) for key, task in TASKS.items()}
BASE = 'coherent-event-transfer-external'
DEVELOPMENT_SEAL = study.harness.seal
LOCK = ROOT / f'wide_transfer/{BASE}-lock.json'
RECEIPT = ROOT / f'wide_transfer/{BASE}-seal-receipt.json'
EXPECTED_SEAL = dict(learner='5443066d1d857f4a1431934d9c08259753cb62e283dbc76110a7eb977688b75e',
                     sha256='615c5d33ea2b14176a41b0029ce8a426d89ca04b7b4c01689f7707385dce5b01',
                     payload_sha256='fc04e00e3eb5891145b627622b7ddac759468ed43d300d0a712fe3af26a89ab2',
                     artifact=16850556437, replays=24, run=49479664195,
                     commit='c385a2c7a9521aab688eebd0a0539f75a700d403')
SOURCES = (
    'WIDE_TRANSFER_COHERENT_EVENT_EXTERNAL.md',
    '.github/workflows/wide-transfer-coherent-event-external.yml',
    'wide_transfer/coherent_event_transfer_external.py',
    'wide_transfer/coherent_event_transfer_external_tasks.py',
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
    if read_json(RECEIPT) != EXPECTED_SEAL or learner != EXPECTED_SEAL['learner']:
        raise ValueError('the published hosted seal must precede task selection')
    return dict(learner=learner, sources={name: file_hash(ROOT / name) for name in SOURCES})


def lock():
    if read_json(LOCK) != manifest():
        raise ValueError('the learner, registered tasks or witness evidence changed')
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
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--headroom', required=True, type=Path)
    args = parser.parse_args()
    with patch.multiple(template, TASKS=TASKS, FAMILIES=FAMILIES):
        template.check_protection()
    write_csv(args.headroom, witnesses.headroom(import_module(__spec__.name)))


if __name__ == '__main__':
    main()
