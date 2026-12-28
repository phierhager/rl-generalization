"""Register fresh tasks after authenticating the unpaired observation-repair learner and evaluator."""

import argparse
import gzip
import json
from functools import cache
from importlib import import_module
from itertools import product
from pathlib import Path
from unittest.mock import patch

from confirmatory.study import file_hash, read_csv, read_json, write_csv, write_json
from wide_transfer import evidence_selected_qualification as qualification
from wide_transfer import live_unpaired_public_chart_runner as study
from wide_transfer import public_cue_transfer_external_panel as template
from wide_transfer import verify_live_unpaired_public_chart_freeze as frozen
from wide_transfer.envelope_panel import Family, OUTSIDE
from wide_transfer.live_additive_recipe_engineering import trace_receipts
from wide_transfer.verify import ROOT


BASE = 'live-unpaired-public-chart-external'
LOCK = ROOT / f'wide_transfer/{BASE}-lock.json'
RECEIPT = f'wide_transfer/{BASE}-seal-receipt.json'
HOSTED = f'wide_transfer/{BASE}-hosted-learner.json'
ARMS, SHARDS, DRAWS = study.ARMS, study.SHARDS, study.DRAWS
SOURCES = ('WIDE_TRANSFER_LIVE_UNPAIRED_PUBLIC_CHART_EXTERNAL.md', f'.github/workflows/wide-transfer-{BASE}.yml',
           'wide_transfer/live_unpaired_public_chart_external.py', 'wide_transfer/live_unpaired_public_chart_external_tasks.py',
           'wide_transfer/verify_live_unpaired_public_chart_external_report.py',
           f'wide_transfer/{BASE}-headroom.csv',
           f'wide_transfer/{BASE}-payout-check.csv', f'wide_transfer/{BASE}-engineering-local.csv', RECEIPT, HOSTED)
reference = template.reference


@cache
def catalogue():
    tasks = import_module('wide_transfer.live_unpaired_public_chart_external_tasks')
    families = {name: Family(task.horizon, task.baseline, name != tasks.REFUSAL) for name, task in tasks.TASKS.items()}
    if (set(families) - {tasks.REFUSAL} != set(tasks.NOMINATIONS) or len(tasks.NOMINATIONS) != 4
            or set(tasks.NOMINATIONS.values()) != {'observation'}
            or tasks.REFUSAL not in families):
        raise ValueError('require four observation nominations and both inadequate-scope controls')
    return tasks, families


def __getattr__(name):
    if name == 'FAMILIES':
        return catalogue()[1]
    if name in ('TASKS', 'NOMINATIONS', 'REFUSAL'):
        return getattr(catalogue()[0], name)
    raise AttributeError(name)


class Episodes(template.Episodes):
    def __init__(self, family, law, switch, seed):
        tasks, families = catalogue()
        with patch.multiple(template, TASKS=tasks.TASKS, FAMILIES=families):
            super().__init__(family, law, switch, seed)


class QualificationPolicy(template.PublicPolicy):
    def advance(self, context, command, observation):
        if self.law != 'observation':
            return super().advance(context, command, observation)
        reading = self.task.decode_observation(observation)
        memory = self.task.remember(reading, context[1], command, self.law) if hasattr(self.task, 'remember') else None
        return reading, memory


def witness(world, law):
    return template.Reference(QualificationPolicy(type(world.task), law), template.unwrap)


def regimes(family):
    return qualification.LAWS if catalogue()[1][family].qualified else OUTSIDE


def ceiling(family, _law):
    return catalogue()[0].TASKS[family].ceiling


def authenticate_learner():
    lock = frozen.lock()
    receipt, hosted = read_json(ROOT / RECEIPT), read_json(ROOT / HOSTED)
    expected = dict(learner=lock, primary=study.PRIMARY, histories=len(frozen.cases()),
                    arm_records=len(frozen.cases()) * len(ARMS), engineering_sha256=file_hash(frozen.FIXTURES[0]),
                    score_sha256=file_hash(frozen.FIXTURES[1]), verdict_sha256=file_hash(frozen.FIXTURES[2]))
    if (hosted != expected or receipt['learner'] != lock or receipt['payload_sha256'] != file_hash(ROOT / HOSTED)
            or receipt['run'] <= 0 or receipt['artifact'] <= 0 or len(receipt['commit']) != 40
            or len(receipt['sha256']) != 64):
        raise ValueError('the held-out panel needs the hosted learner and scorer reproduction')
    return lock


def manifest():
    learner = authenticate_learner()
    catalogue()
    return dict(learner=learner, sources={name: file_hash(ROOT / name) for name in SOURCES})


@cache
def lock():
    if read_json(LOCK) != manifest():
        raise ValueError('the registered observation-repair panel changed')
    return file_hash(LOCK)


def matrix(shards=SHARDS):
    lock()
    return [dict(task=family, law=law, shard=shard) for family in catalogue()[1]
            for law, shard in product(regimes(family), range(shards))]


def roster(family, law, shard, engineering=False):
    if family not in catalogue()[1] or law not in regimes(family) or not 0 <= shard < SHARDS:
        raise ValueError('select a registered family, law and shard')
    return [(family, law, draw) for draw in ((study.ENGINEERING,) if engineering else DRAWS[shard::SHARDS])]


def registration():
    return study.registration(import_module(__name__))


def verify_engineering(directory):
    def key(row):
        return row['family'], row['law'], row['arm']

    rows = read_csv(ROOT / f'wide_transfer/{BASE}-engineering-local.csv')
    expected = {key(row): row['trace_sha256'] for row in rows}
    signed = {}
    for family, law in ((family, law) for family in catalogue()[1] for law in regimes(family)):
        with gzip.open(directory / f'{family}-{law}-0.jsonl.gz', 'rt', encoding='utf-8') as stream:
            record = json.loads(stream.readline())
            if record['draw'] != study.ENGINEERING or stream.readline():
                raise ValueError('each engineering shard must contain only the reserved identity')
        signed.update({key(row): row['trace_sha256'] for row in trace_receipts(record)})
    if len(rows) != len(expected) or signed != expected:
        raise ValueError('the hosted engineering traces differ from the registered local receipts')


def main():
    cli = argparse.ArgumentParser(description=__doc__)
    commands = cli.add_subparsers(dest='command', required=True)
    commands.add_parser('seal')
    commands.add_parser('matrix')
    quality = commands.add_parser('qualify')
    quality.add_argument('--headroom', type=Path, required=True)
    quality.add_argument('--payout-check', type=Path, required=True)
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
    action = options.pop('command')
    design = import_module(__spec__.name)
    if action == 'seal':
        write_json(LOCK, manifest())
    elif action == 'matrix':
        print(json.dumps(dict(include=matrix())))
    elif action == 'qualify':
        authenticate_learner()
        tasks, families = catalogue()
        with patch.multiple(template, TASKS=tasks.TASKS, FAMILIES=families):
            template.check_protection()
        write_csv(options['headroom'], qualification.headroom(design))
        write_csv(options['payout_check'], list(tasks.payout_check()))
    else:
        with design.registration():
            (study.harness.generate if action == 'generate' else study.harness.assemble)(**options)


if __name__ == '__main__':
    main()
