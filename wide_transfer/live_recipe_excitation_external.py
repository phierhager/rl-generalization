"""Register fresh tasks after authenticating the targeted scout and evaluator."""

import argparse
import json
from fractions import Fraction
from functools import cache
from importlib import import_module
from itertools import product
from pathlib import Path
from unittest.mock import patch

from confirmatory.study import file_hash, read_json, write_csv, write_json
from wide_transfer import evidence_selected_qualification as qualification
from wide_transfer import live_recipe_excitation_runner as study
from wide_transfer import public_cue_transfer_external_panel as template
from wide_transfer import verify_live_recipe_excitation_freeze as frozen
from wide_transfer.envelope_panel import Family, OUTSIDE
from wide_transfer.offline_recipe_probe_excitation import lot_readings
from wide_transfer.offline_recipe_wrap_identification import coverage, evidence_in_lot
from wide_transfer.verify import ROOT


BASE = 'live-recipe-excitation-external'
LOCK = ROOT / f'wide_transfer/{BASE}-lock.json'
RECEIPT = f'wide_transfer/{BASE}-seal-receipt.json'
HOSTED = f'wide_transfer/{BASE}-hosted-learner.json'
ARMS, SHARDS, DRAWS = study.ARMS, study.SHARDS, study.DRAWS
SOURCES = ('WIDE_TRANSFER_LIVE_RECIPE_EXCITATION_EXTERNAL.md', f'.github/workflows/wide-transfer-{BASE}.yml',
           'wide_transfer/live_recipe_excitation_external.py', 'wide_transfer/live_recipe_excitation_external_tasks.py',
           'wide_transfer/verify_live_recipe_excitation_external_report.py', 'wide_transfer/offline_recipe_probe_excitation.py',
           'wide_transfer/offline_recipe_wrap_identification.py', f'wide_transfer/{BASE}-headroom.csv',
           f'wide_transfer/{BASE}-payout-check.csv', f'wide_transfer/{BASE}-wrap-forecast.csv', RECEIPT, HOSTED)
reference, witness = template.reference, template.witness


@cache
def catalogue():
    tasks = import_module('wide_transfer.live_recipe_excitation_external_tasks')
    families = {name: Family(task.horizon, task.baseline, name != tasks.REFUSAL) for name, task in tasks.TASKS.items()}
    if (set(families) - {tasks.REFUSAL} != set(tasks.NOMINATIONS) or len(tasks.NOMINATIONS) != 4
            or set(tasks.NOMINATIONS.values()) != {'dynamics', 'objective', 'actions', 'observation'}
            or tasks.REFUSAL not in families):
        raise ValueError('require distinct nominations and both inadequate-scope controls')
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


def regimes(family):
    return qualification.LAWS if catalogue()[1][family].qualified else OUTSIDE


def ceiling(family, _law):
    return catalogue()[0].TASKS[family].ceiling


def authenticate_learner():
    lock = frozen.lock()
    receipt, hosted = read_json(ROOT / RECEIPT), read_json(ROOT / HOSTED)
    expected = dict(learner=lock, primary=study.PRIMARY, histories=len(frozen.cases()),
                    arm_records=len(frozen.cases()) * len(ARMS), engineering_sha256=file_hash(frozen.HISTORIES),
                    score_sha256=file_hash(frozen.CELLS), verdict_sha256=file_hash(frozen.VERDICT))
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
        raise ValueError('the registered targeted scout panel changed')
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


def wrap_forecast(tasks):
    for family, law in tasks.WRAPPED.items():
        task = tasks.TASKS[family]
        radix, effects = task.precision, task.effects(law)
        opens = lot_readings(task.strokes, radix, task.modulus, task.scale, task.offset)
        shift = max(task.scale * (radix**2 * x + radix * y + z) for x, y, z in effects)
        reachable = Fraction(sum(weight for reading, weight in opens.items()
                                 if reading + (task.strokes - 1) * shift >= task.modulus), sum(opens.values()))
        evidence = evidence_in_lot(task.strokes, radix, effects, task.modulus, task.scale, task.offset)
        for row in coverage(evidence, task.surfaces, 4):
            maximum = 1 - (1 - reachable)**row['surfaces']
            if Fraction(row['exact_wrap_identification']) > maximum:
                raise ValueError('scout witness forecast cannot exceed reachable openings')
            yield dict(family=family, law=law, reachable_opening=str(reachable), upper_bound=float(maximum),
                       exact_upper_bound=str(maximum), **row)


def main():
    cli = argparse.ArgumentParser(description=__doc__)
    commands = cli.add_subparsers(dest='command', required=True)
    commands.add_parser('seal')
    commands.add_parser('matrix')
    quality = commands.add_parser('qualify')
    quality.add_argument('--headroom', type=Path, required=True)
    quality.add_argument('--payout-check', type=Path, required=True)
    quality.add_argument('--wrap-forecast', type=Path, required=True)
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
        write_csv(options['wrap_forecast'], list(wrap_forecast(tasks)))
    else:
        with design.registration():
            (study.harness.generate if action == 'generate' else study.harness.assemble)(**options)


if __name__ == '__main__':
    main()
