"""Register the external families after authenticating the adaptive learner seal."""

import argparse
from collections import Counter
from functools import cache
from importlib import import_module
from itertools import product
import json
from pathlib import Path
from unittest.mock import patch

from confirmatory.study import file_hash, read_json, write_csv, write_json
from wide_transfer import adaptive_evidence_transfer_runner as study
from wide_transfer import evidence_selected_qualification as witnesses
from wide_transfer import public_cue_transfer_external_panel as template
from wide_transfer import verify_adaptive_evidence_transfer as frozen
from wide_transfer.envelope_panel import Family, OUTSIDE
from wide_transfer.panel import REGIMES
from wide_transfer.verify import ROOT


BASE = 'adaptive-evidence-transfer-external'
LOCK = ROOT / f'wide_transfer/{BASE}-lock.json'
RECEIPT = f'wide_transfer/{BASE}-seal-receipt.json'
HOSTED = f'wide_transfer/{BASE}-hosted-learner.json'
SOURCES = ('WIDE_TRANSFER_ADAPTIVE_EVIDENCE_TRANSFER_EXTERNAL.md',
           f'.github/workflows/wide-transfer-{BASE}.yml',
           'wide_transfer/adaptive_evidence_transfer_external.py',
           'wide_transfer/adaptive_evidence_transfer_external_tasks.py',
           'wide_transfer/verify_adaptive_evidence_transfer_external_report.py',
           f'wide_transfer/{BASE}-headroom.csv', f'wide_transfer/{BASE}-payout-check.csv', RECEIPT, HOSTED)
reference, witness = template.reference, template.witness


@cache
def catalogue():
    tasks = import_module('wide_transfer.adaptive_evidence_transfer_external_tasks')
    families = {name: Family(task.horizon, task.baseline, name != tasks.REFUSAL) for name, task in tasks.TASKS.items()}
    if (set(tasks.NOMINATIONS) != set(tasks.MECHANISMS) or set(families) - {tasks.REFUSAL} != set(tasks.NOMINATIONS)
            or Counter(tasks.MECHANISMS.values()) != dict.fromkeys(study.PREDICTED, 2)
            or set(tasks.NOMINATIONS.values()) - set(REGIMES) or tasks.REFUSAL not in families):
        raise ValueError('require two new families per evidence mechanism and one refusal family')
    return tasks, families


def __getattr__(name):
    if name == 'FAMILIES':
        return catalogue()[1]
    if name in {'TASKS', 'NOMINATIONS', 'REFUSAL', 'MECHANISMS'}:
        return getattr(catalogue()[0], name)
    raise AttributeError(name)


class Episodes(template.Episodes):
    def __init__(self, family, law, switch, seed):
        tasks, families = catalogue()
        with patch.multiple(template, TASKS=tasks.TASKS, FAMILIES=families):
            super().__init__(family, law, switch, seed)


def regimes(family):
    return witnesses.LAWS if catalogue()[1][family].qualified else OUTSIDE


def ceiling(family, _law):
    return catalogue()[0].TASKS[family].ceiling


def authenticate_learner():
    learner = frozen.verify()
    receipt, hosted = read_json(ROOT / RECEIPT), read_json(ROOT / HOSTED)
    if (receipt['learner'] != learner or hosted['learner'] != learner
            or hosted['preceding'] != frozen.predecessor()
            or receipt['payload_sha256'] != file_hash(ROOT / HOSTED) or receipt['replays'] != len(frozen.CASES)
            or receipt['run'] <= 0 or receipt['artifact'] <= 0 or len(receipt['commit']) != 40
            or len(receipt['sha256']) != 64):
        raise ValueError('authenticate the hosted preselection seal before registering the external families')
    frozen.authenticated_engineering(hosted['replays'])
    return learner


def manifest():
    learner = authenticate_learner()
    catalogue()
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
    cli = argparse.ArgumentParser(description=__doc__)
    commands = cli.add_subparsers(dest='command', required=True)
    commands.add_parser('seal')
    commands.add_parser('matrix')
    qualify = commands.add_parser('qualify')
    qualify.add_argument('--headroom', type=Path, required=True)
    qualify.add_argument('--payout-check', type=Path, required=True)
    generate = commands.add_parser('generate')
    generate.add_argument('--family', required=True)
    generate.add_argument('--law', required=True)
    generate.add_argument('--shard', type=int, required=True)
    generate.add_argument('--output', type=Path, required=True)
    generate.add_argument('--engineering', action='store_true')
    generate.add_argument('--workers', type=int, default=2)
    assemble = commands.add_parser('assemble')
    assemble.add_argument('--source', type=Path, required=True)
    assemble.add_argument('--output', type=Path, required=True)
    options = vars(cli.parse_args())
    command = options.pop('command')
    design = import_module(__spec__.name)
    if command == 'seal':
        write_json(LOCK, manifest())
    elif command == 'matrix':
        print(json.dumps(dict(include=matrix())))
    elif command == 'qualify':
        authenticate_learner()
        tasks, families = catalogue()
        with patch.multiple(template, TASKS=tasks.TASKS, FAMILIES=families):
            template.check_protection()
        write_csv(options['headroom'], witnesses.headroom(design))
        write_csv(options['payout_check'], list(tasks.payout_check(design)))
    else:
        with study.registration(design):
            (study.harness.generate if command == 'generate' else study.harness.assemble)(**options)


if __name__ == '__main__':
    main()
