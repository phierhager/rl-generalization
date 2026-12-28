"""Register new tasks for the sealed probe-matched pressure comparison."""

import argparse
from functools import cache
from importlib import import_module
from itertools import product
from pathlib import Path
import sys
from unittest.mock import patch

from confirmatory.study import file_hash, read_json, write_csv
from wide_transfer import evidence_selected_qualification as witnesses
from wide_transfer import matched_pressure_transfer_runner as study
from wide_transfer import public_cue_transfer_external_panel as template
from wide_transfer import verify_matched_pressure_transfer as frozen
from wide_transfer.envelope_panel import Family, OUTSIDE
from wide_transfer.verify import ROOT


BASE = 'matched-pressure-transfer-external'
SEAL_COMMIT = '50ad6f555181fe47b8f0798a3682430ddbed4d18'
SEAL_RUN = 49681867176
LOCK = ROOT / f'wide_transfer/{BASE}-lock.json'
RECEIPT = ROOT / f'wide_transfer/{BASE}-seal-receipt.json'
SOURCES = ('WIDE_TRANSFER_MATCHED_PRESSURE_TRANSFER_EXTERNAL.md',
           '.github/workflows/wide-transfer-matched-pressure-transfer-external.yml',
           'wide_transfer/matched_pressure_transfer_external.py',
           'wide_transfer/matched_pressure_transfer_external_tasks.py',
           'wide_transfer/verify_matched_pressure_transfer_external_report.py',
           f'wide_transfer/{BASE}-headroom.csv', f'wide_transfer/{BASE}-payout-check.csv',
           f'wide_transfer/{BASE}-seal-receipt.json')
reference, witness = template.reference, template.witness


@cache
def task_catalogue():
    tasks = import_module('wide_transfer.matched_pressure_transfer_external_tasks')
    families = {name: Family(task.horizon, task.baseline, name != tasks.REFUSAL) for name, task in tasks.TASKS.items()}
    return tasks, families


def __getattr__(name):
    if name == 'FAMILIES':
        return task_catalogue()[1]
    if name in {'TASKS', 'NOMINATIONS', 'REFUSAL'}:
        return getattr(task_catalogue()[0], name)
    raise AttributeError(name)


class Episodes(template.Episodes):
    def __init__(self, family, law, switch, seed):
        tasks, families = task_catalogue()
        with patch.multiple(template, TASKS=tasks.TASKS, FAMILIES=families):
            super().__init__(family, law, switch, seed)


def regimes(family):
    return witnesses.LAWS if task_catalogue()[1][family].qualified else OUTSIDE


def ceiling(family, _law):
    return task_catalogue()[0].TASKS[family].ceiling


def manifest():
    learner = frozen.verify()
    receipt = read_json(RECEIPT)
    if (receipt['commit'] != SEAL_COMMIT or receipt['run'] != SEAL_RUN or receipt['learner'] != learner
            or receipt['replays'] != len(frozen.CASES) or receipt['artifact'] <= 0
            or any(len(receipt[key]) != 64 for key in ('sha256', 'payload_sha256'))):
        raise ValueError('authenticate the hosted proof of the frozen learner before registering new families')
    return dict(learner=learner, sources={name: file_hash(ROOT / name) for name in SOURCES})


@cache
def lock():
    if read_json(LOCK) != manifest():
        raise ValueError('the assessment no longer matches the authenticated registration')
    return file_hash(LOCK)


def matrix(shards=study.SHARDS):
    lock()
    return [dict(task=family, law=law, shard=shard) for family in task_catalogue()[1]
            for law, shard in product(regimes(family), range(shards))]


def roster(family, law, shard, engineering=False):
    if family not in task_catalogue()[1] or law not in regimes(family) or not 0 <= shard < study.SHARDS:
        raise ValueError('use the registered family, law and shard')
    draws = (study.ENGINEERING,) if engineering else study.DRAWS[shard::study.SHARDS]
    return [(family, law, draw) for draw in draws]


def qualifications():
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument('--headroom', required=True, type=Path)
    cli.add_argument('--payout-check', required=True, type=Path)
    args = cli.parse_args()
    tasks, families = task_catalogue()
    with patch.multiple(template, TASKS=tasks.TASKS, FAMILIES=families):
        template.check_protection()
    write_csv(args.headroom, witnesses.headroom(import_module(__spec__.name)))
    write_csv(args.payout_check, list(tasks.payout_check()))


if __name__ == '__main__':
    if sys.argv[1:2] == ['--design']:
        with patch.object(study.comparator, 'registration', study.registration):
            study.comparator.main()
    else:
        qualifications()
