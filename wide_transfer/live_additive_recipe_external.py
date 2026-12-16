"""Register the independent live recipe panel after the hosted learner seal."""

import argparse
import json
from functools import cache
from importlib import import_module
from itertools import product
from pathlib import Path
from unittest.mock import patch

from confirmatory.study import file_hash, read_json, write_csv, write_json
from wide_transfer import evidence_selected_qualification as witnesses
from wide_transfer import live_additive_recipe_runner as study
from wide_transfer import public_cue_transfer_external_panel as template
from wide_transfer import verify_live_additive_recipe_freeze as frozen
from wide_transfer.envelope_panel import Family, OUTSIDE
from wide_transfer.verify import ROOT


BASE = 'live-additive-recipe-external'
LOCK = ROOT / f'wide_transfer/{BASE}-lock.json'
RECEIPT = f'wide_transfer/{BASE}-seal-receipt.json'
HOSTED = f'wide_transfer/{BASE}-hosted-learner.json'
ARMS, SHARDS, DRAWS = study.ARMS, study.SHARDS, study.DRAWS
SOURCES = ('WIDE_TRANSFER_LIVE_ADDITIVE_RECIPE_EXTERNAL.md', f'.github/workflows/wide-transfer-{BASE}.yml',
           'wide_transfer/live_additive_recipe_external.py', 'wide_transfer/live_additive_recipe_external_tasks.py',
           'wide_transfer/verify_live_additive_recipe_external_report.py', 'wide_transfer/live_additive_recipe_path_support.py',
           'wide_transfer/live_additive_recipe_wrap_audit.py',
           'OFFLINE_RECIPE_WRAP_TRANSFER_FORECAST.md', 'wide_transfer/offline_recipe_wrap_transfer_forecast.py',
           'wide_transfer/offline-recipe-wrap-transfer-forecast.csv', 'wide_transfer/offline_recipe_wrap_identification.py',
           f'wide_transfer/{BASE}-headroom.csv',
           f'wide_transfer/{BASE}-payout-check.csv', RECEIPT, HOSTED)
reference, witness = template.reference, template.witness


@cache
def catalogue():
    tasks = import_module('wide_transfer.live_additive_recipe_external_tasks')
    families = {name: Family(task.horizon, task.baseline, name != tasks.REFUSAL) for name, task in tasks.TASKS.items()}
    if (len(tasks.NOMINATIONS) != 4 or set(families) - {tasks.REFUSAL} != set(tasks.NOMINATIONS)
            or set(tasks.NOMINATIONS.values()) != {'dynamics', 'objective', 'actions', 'observation'}
            or tasks.REFUSAL not in families):
        raise ValueError('require each of the four edit types and the inadequate-protection controls')
    return tasks, families


def __getattr__(name):
    if name == 'FAMILIES':
        return catalogue()[1]
    if name in {'TASKS', 'NOMINATIONS', 'REFUSAL'}:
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
    learner = frozen.lock()
    histories = len(frozen.choices())
    receipt, hosted = read_json(ROOT / RECEIPT), read_json(ROOT / HOSTED)
    if (receipt['learner'] != learner or hosted['learner'] != learner or hosted['primary'] != study.PRIMARY
            or hosted['engineering_sha256'] != file_hash(frozen.FIXTURE)
            or hosted['histories'] != histories or hosted['arm_records'] != histories * len(study.ARMS)
            or hosted['score_sha256'] != file_hash(frozen.SCORER)
            or hosted['verdict_sha256'] != file_hash(frozen.VERDICT)
            or receipt['payload_sha256'] != file_hash(ROOT / HOSTED)
            or receipt['run'] <= 0 or receipt['artifact'] <= 0 or len(receipt['commit']) != 40
            or len(receipt['sha256']) != 64):
        raise ValueError('select environment families only after authenticating the hosted learner and evaluator')
    return learner


def manifest():
    learner = authenticate_learner()
    catalogue()
    return dict(learner=learner, sources={name: file_hash(ROOT / name) for name in SOURCES})


@cache
def lock():
    if read_json(LOCK) != manifest():
        raise ValueError('the external action-memory registration changed')
    return file_hash(LOCK)


def matrix(shards=SHARDS):
    lock()
    return [dict(task=family, law=law, shard=shard) for family in catalogue()[1]
            for law, shard in product(regimes(family), range(shards))]


def roster(family, law, shard, engineering=False):
    if family not in catalogue()[1] or law not in regimes(family) or not 0 <= shard < SHARDS:
        raise ValueError('select a registered family, law and source shard')
    draws = (study.ENGINEERING,) if engineering else DRAWS[shard::SHARDS]
    return [(family, law, draw) for draw in draws]


def compare(identity):
    return study.evaluate_case(__name__, identity)


def registration():
    return study.registration(import_module(__name__))


def main():
    cli = argparse.ArgumentParser(description=__doc__)
    commands = cli.add_subparsers(dest='command', required=True)
    commands.add_parser('seal')
    commands.add_parser('matrix')
    qualification = commands.add_parser('qualify')
    qualification.add_argument('--headroom', type=Path, required=True)
    qualification.add_argument('--payout-check', type=Path, required=True)
    source = commands.add_parser('generate')
    source.add_argument('--family', required=True)
    source.add_argument('--law', required=True)
    source.add_argument('--shard', type=int, required=True)
    source.add_argument('--output', type=Path, required=True)
    source.add_argument('--engineering', action='store_true')
    source.add_argument('--workers', type=int, default=2)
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
        with design.registration():
            (study.harness.generate if command == 'generate' else study.harness.assemble)(**options)


if __name__ == '__main__':
    main()
