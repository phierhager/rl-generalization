"""Register the first-assessment roster after authenticating the learner seal."""

import argparse
from functools import cache
from importlib import import_module
from itertools import product
import json
from pathlib import Path
from unittest.mock import patch

from confirmatory.study import file_hash, read_json, write_csv, write_json
from wide_transfer import evidence_selected_qualification as qualification
from wide_transfer import public_cue_transfer_external_panel as template
from wide_transfer import repeated_history_transfer_runner as study
from wide_transfer import verify_repeated_history_transfer as sealed
from wide_transfer.envelope_panel import Family, OUTSIDE
from wide_transfer.verify import ROOT


BASE = 'repeated-history-transfer-external'
LOCK = ROOT / f'wide_transfer/{BASE}-lock.json'
RECEIPT = ROOT / f'wide_transfer/{BASE}-seal-receipt.json'
SOURCES = ('WIDE_TRANSFER_REPEATED_HISTORY_TRANSFER_EXTERNAL.md',
           '.github/workflows/wide-transfer-repeated-history-transfer-external.yml',
           'wide_transfer/repeated_history_transfer_external.py',
           'wide_transfer/repeated_history_transfer_external_tasks.py',
           'wide_transfer/verify_repeated_history_transfer_external_report.py',
           f'wide_transfer/{BASE}-headroom.csv', f'wide_transfer/{BASE}-payout-check.csv',
           RECEIPT.relative_to(ROOT).as_posix())
reference, witness = template.reference, template.witness


@cache
def catalogue():
    tasks = import_module('wide_transfer.repeated_history_transfer_external_tasks')
    families = {name: Family(task.horizon, task.baseline, name != tasks.REFUSAL) for name, task in tasks.TASKS.items()}
    return tasks, families


def __getattr__(name):
    if name == 'FAMILIES':
        return catalogue()[1]
    if name in {'NOMINATIONS', 'REFUSAL', 'TASKS'}:
        return getattr(catalogue()[0], name)
    raise AttributeError(name)


class Episodes(template.Episodes):
    def __init__(self, family, law, switch, seed):
        tasks, families = catalogue()
        with patch.multiple(template, TASKS=tasks.TASKS, FAMILIES=families):
            super().__init__(family, law, switch, seed)


def regimes(family):
    return qualification.LAWS if catalogue()[1][family].qualified else OUTSIDE


def ceiling(family, _law):
    return catalogue()[0].TASKS[family].ceiling


def manifest():
    learner = sealed.verify()
    receipt = read_json(RECEIPT)
    if (receipt['learner'] != learner or receipt['replays'] != len(sealed.CASES) or receipt['artifact'] <= 0
            or receipt['run'] <= 0 or len(receipt['commit']) != 40
            or any(len(receipt[key]) != 64 for key in ('sha256', 'payload_sha256'))):
        raise ValueError('authenticate the hosted learner seal before using the external task roster')
    return dict(learner=learner, sources={name: file_hash(ROOT / name) for name in SOURCES})


@cache
def lock():
    if read_json(LOCK) != manifest():
        raise ValueError('the learner or external assessment registration changed')
    return file_hash(LOCK)


def matrix(shards=study.SHARDS):
    lock()
    return [dict(task=family, law=law, shard=shard) for family in catalogue()[1]
            for law, shard in product(regimes(family), range(shards))]


def roster(family, law, shard, engineering=False):
    if family not in catalogue()[1] or law not in regimes(family) or not 0 <= shard < study.SHARDS:
        raise ValueError('select a registered family, law and shard')
    draws = (study.ENGINEERING,) if engineering else study.DRAWS[shard::study.SHARDS]
    return [(family, law, draw) for draw in draws]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest='command', required=True)
    commands.add_parser('seal')
    commands.add_parser('matrix')
    checks = commands.add_parser('qualify')
    checks.add_argument('--headroom', type=Path, required=True)
    checks.add_argument('--payout-check', type=Path, required=True)
    generation = commands.add_parser('generate')
    generation.add_argument('--family', required=True)
    generation.add_argument('--law', required=True)
    generation.add_argument('--shard', type=int, required=True)
    generation.add_argument('--output', type=Path, required=True)
    generation.add_argument('--engineering', action='store_true')
    generation.add_argument('--workers', type=int, default=2)
    assembly = commands.add_parser('assemble')
    assembly.add_argument('--source', type=Path, required=True)
    assembly.add_argument('--output', type=Path, required=True)
    options = vars(parser.parse_args())
    command = options.pop('command')
    panel = import_module(__spec__.name)
    if command == 'seal':
        write_json(LOCK, manifest())
    elif command == 'qualify':
        tasks, families = catalogue()
        with patch.multiple(template, TASKS=tasks.TASKS, FAMILIES=families):
            template.check_protection()
        write_csv(options['headroom'], qualification.headroom(panel))
        write_csv(options['payout_check'], list(tasks.payout_check()))
    elif command == 'matrix':
        print(json.dumps(dict(include=matrix())))
    else:
        operation = study.harness.generate if command == 'generate' else study.harness.assemble
        with study.registration(panel):
            operation(**options)


if __name__ == '__main__':
    main()
