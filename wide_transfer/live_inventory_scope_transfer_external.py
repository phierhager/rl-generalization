"""Register unassessed environments against the hosted inventory-scope learner."""

import argparse
from concurrent.futures import ProcessPoolExecutor
from functools import partial
import gzip
from hashlib import sha256
from importlib import import_module
from itertools import product
import json
from pathlib import Path
from statistics import mean
from unittest.mock import patch

from confirmatory.study import file_hash, read_json, write_csv, write_json
from wide_transfer import evidence_selected_qualification as qualification
from wide_transfer import live_action_memory_external_tasks as payout
from wide_transfer import live_local_scope_transfer_external as existing
from wide_transfer import live_inventory_scope_transfer_external_tasks as tasks
from wide_transfer import live_inventory_scope_transfer_runner as study
from wide_transfer import verify_live_inventory_scope_freeze as frozen
from wide_transfer import public_cue_transfer_external_panel as template
from wide_transfer.envelope_panel import Family, OUTSIDE
from wide_transfer.panel import REGIMES
from wide_transfer.verify import ROOT


BASE = 'live-inventory-scope-transfer-external'
LOCK = ROOT / f'wide_transfer/{BASE}-lock.json'
RECEIPT = ROOT / f'wide_transfer/{BASE}-seal-receipt.json'
HOSTED = ROOT / f'wide_transfer/{BASE}-hosted-learner.json'
FIXTURE = ROOT / f'wide_transfer/{BASE}-engineering.json'
QUALIFICATION = tuple(f'{BASE}-{kind}.csv' for kind in ('headroom', 'payout-check'))
WORKFLOW = f'.github/workflows/wide-transfer-{BASE}.yml'
FREEZE_RUN, FREEZE_ARTIFACT = 50586091330, 17349871411
FREEZE_COMMIT = 'fd4cf26c1185cb5cb700a4930c624e5152afe919'
FREEZE_ARCHIVE = 'd3f95e743b99fbee9dc180c7d5324de10eb726251baf7a32918a9815780115c2'
SOURCES = (
    'WIDE_TRANSFER_LIVE_INVENTORY_SCOPE_TRANSFER_EXTERNAL.md', WORKFLOW,
    'wide_transfer/live_inventory_scope_transfer_external.py',
    'wide_transfer/live_inventory_scope_transfer_external_tasks.py',
    'wide_transfer/verify_live_inventory_scope_transfer_external_report.py',
    *(f'wide_transfer/{name}' for name in QUALIFICATION),
    *(path.relative_to(ROOT).as_posix() for path in (FIXTURE, RECEIPT, HOSTED)),
)
TASKS, NOMINATIONS, REFUSAL = tasks.TASKS, tasks.NOMINATIONS, tasks.REFUSAL
FAMILIES = {name: Family(task.horizon, task.baseline, name != REFUSAL) for name, task in TASKS.items()}
reference, witness = template.reference, template.witness


class Episodes(template.Episodes):
    def __init__(self, family, law, switch, seed):
        with patch.multiple(template, TASKS=TASKS, FAMILIES=FAMILIES):
            super().__init__(family, law, switch, seed)


def regimes(family):
    return qualification.LAWS if FAMILIES[family].qualified else OUTSIDE


def ceiling(family, _law):
    return TASKS[family].ceiling


def authenticate_learner():
    learner = frozen.lock()
    hosted = read_json(HOSTED)
    expected = dict(registration=learner, arms=list(study.ARMS), histories=len(frozen.CASES),
                    arm_records=len(frozen.CASES) * len(study.ARMS),
                    fixtures={path.name: file_hash(path) for path in frozen.FIXTURES})
    receipt = read_json(RECEIPT)
    authenticated = dict(run=FREEZE_RUN, artifact=FREEZE_ARTIFACT, commit=FREEZE_COMMIT,
                         archive_sha256=FREEZE_ARCHIVE, registration=learner, hosted=file_hash(HOSTED))
    if hosted != expected or receipt != authenticated:
        raise ValueError('require the authenticated hosted inventory freeze before registering the roster')
    return learner


def manifest():
    if (set(FAMILIES) - {REFUSAL} != set(NOMINATIONS) or len(NOMINATIONS) != 4
            or set(NOMINATIONS.values()) != set(REGIMES) - {'stationary'}):
        raise ValueError('require four independently nominated changes and refusal controls')
    return dict(learner=authenticate_learner(), sources={name: file_hash(ROOT / name) for name in SOURCES})


def lock():
    if read_json(LOCK) != manifest():
        raise ValueError('the external roster or frozen live learner changed')
    return file_hash(LOCK)


def roster(family, law, shard, engineering=False):
    if family not in FAMILIES or law not in regimes(family) or not 0 <= shard < study.SHARDS:
        raise ValueError('select a registered family, law and shard')
    draws = (study.ENGINEERING,) if engineering else study.DRAWS[shard::study.SHARDS]
    return [(family, law, draw) for draw in draws]


def matrix(shards=study.SHARDS):
    lock()
    return [dict(task=family, law=law, shard=shard)
            for family in FAMILIES for law, shard in product(regimes(family), range(shards))]


def registration():
    return study.registration(import_module(__name__))


def payout_check():
    with patch.object(payout, 'TASKS', TASKS):
        for family, law in product(NOMINATIONS, REGIMES):
            seed = f'{BASE}:payoff-scale:{family}:{law}'
            values = [payout.payout(family, law, f'{seed}:{draw}') for draw in range(32)]
            yield dict(family=family, law=law, draws=len(values), positive=sum(value > 0. for value in values),
                       graded=sum(0. < value < 1. for value in values), mean_random_gain=mean(values),
                       min_gain=min(values), max_gain=max(values))


def qualify(output):
    authenticate_learner()
    with patch.multiple(template, TASKS=TASKS, FAMILIES=FAMILIES):
        template.check_protection()
    output.mkdir(parents=True, exist_ok=True)
    write_csv(output / QUALIFICATION[0], qualification.headroom(import_module(__name__)))
    write_csv(output / QUALIFICATION[1], list(payout_check()))


def engineering(output, workers):
    authenticate_learner()
    identities = [(family, law, study.ENGINEERING) for family in FAMILIES for law in regimes(family)]
    digests = {}
    with ProcessPoolExecutor(max_workers=workers) as pool:
        for identity, row in zip(identities, pool.map(partial(study.evaluate_case, __name__), identities), strict=True):
            if any(trace.get('paid_loss') or trace.get('scope_failure') for trace in row['arms'].values()):
                raise ValueError('the reserved trace must preserve the protected interface')
            digests[f'{identity[0]}:{identity[1]}'] = sha256(existing.canonical(row)).hexdigest()
    write_json(output, digests)


def verify_engineering(directory):
    digests = {}
    for job in matrix(1):
        family, law = job['task'], job['law']
        source = directory / f'{family}-{law}-0.jsonl.gz'
        line, = gzip.decompress(source.read_bytes()).splitlines()
        row = json.loads(line)
        if (row['family'], row['law'], row['draw']) != (family, law, study.ENGINEERING):
            raise ValueError('the archived history must preserve the reserved identity')
        digests[f'{family}:{law}'] = sha256(line).hexdigest()
    if digests != read_json(FIXTURE):
        raise ValueError('the hosted engineering stream differs from the sealed fixture')


def main():
    cli = argparse.ArgumentParser(description=__doc__)
    commands = cli.add_subparsers(dest='command', required=True)
    commands.add_parser('seal')
    commands.add_parser('matrix')
    qualification_cli = commands.add_parser('qualify')
    qualification_cli.add_argument('--output', type=Path, required=True)
    fixture = commands.add_parser('fixture')
    fixture.add_argument('--output', type=Path, required=True)
    fixture.add_argument('--workers', type=int, default=4)
    check = commands.add_parser('check-engineering')
    check.add_argument('--directory', type=Path, required=True)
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
    args = vars(cli.parse_args())
    action = args.pop('command')
    registered = import_module(__spec__.name)
    if action == 'seal':
        write_json(LOCK, manifest())
    elif action == 'matrix':
        print(json.dumps(dict(include=matrix())))
    elif action == 'qualify':
        registered.qualify(**args)
    elif action == 'fixture':
        registered.engineering(**args)
    elif action == 'check-engineering':
        verify_engineering(**args)
    else:
        with registered.registration():
            (study.harness.generate if action == 'generate' else study.harness.assemble)(**args)


if __name__ == '__main__':
    main()
