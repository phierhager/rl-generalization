"""Register independent scope-transfer families after the verified hosted freeze."""

import argparse
from concurrent.futures import ProcessPoolExecutor
from functools import partial
import gzip
from hashlib import sha256
from importlib import import_module
from itertools import product
import json
from pathlib import Path
from unittest.mock import patch

from confirmatory.study import file_hash, read_json, write_csv, write_json
from wide_transfer import evidence_selected_qualification as qualification
from wide_transfer import live_local_scope_transfer_external_tasks as tasks
from wide_transfer import live_local_scope_transfer_runner as study
from wide_transfer import public_cue_transfer_external_panel as template
from wide_transfer import verify_live_local_scope_transfer_freeze as frozen
from wide_transfer.envelope_panel import Family, OUTSIDE
from wide_transfer.panel import REGIMES
from wide_transfer.verify import ROOT


BASE = 'live-local-scope-transfer-external'
LOCK = ROOT / f'wide_transfer/{BASE}-lock.json'
RECEIPT = ROOT / f'wide_transfer/{BASE}-seal-receipt.json'
HOSTED = ROOT / f'wide_transfer/{BASE}-hosted-learner.json'
FIXTURE = ROOT / f'wide_transfer/{BASE}-engineering.json'
QUALIFICATION = tuple(f'{BASE}-{kind}.csv' for kind in ('headroom', 'payout-check', 'masked-reentry'))
WORKFLOW = f'.github/workflows/wide-transfer-{BASE}.yml'
SOURCES = (
    'WIDE_TRANSFER_LIVE_LOCAL_SCOPE_TRANSFER_EXTERNAL.md', WORKFLOW,
    'wide_transfer/live_local_scope_transfer_external.py',
    'wide_transfer/live_local_scope_transfer_external_tasks.py',
    'wide_transfer/live_local_scope_transfer_external_native.py',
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
    hosted, receipt = read_json(HOSTED), read_json(RECEIPT)
    expected = dict(learner=learner, primary=study.PRIMARY, histories=len(frozen.cases()),
                    arm_records=len(frozen.cases()) * len(study.ARMS), engineering_sha256=file_hash(frozen.FIXTURES[0]),
                    score_sha256=file_hash(frozen.FIXTURES[1]), verdict_sha256=file_hash(frozen.FIXTURES[2]))
    if (hosted != expected or receipt['learner'] != learner or receipt['payload_sha256'] != file_hash(HOSTED)
            or receipt['run'] <= 0 or receipt['artifact'] <= 0 or len(receipt['commit']) != 40
            or len(receipt['sha256']) != 64):
        raise ValueError('require the independently authenticated hosted learner and scorer')
    return learner


def manifest():
    if (set(FAMILIES) - {REFUSAL} != set(NOMINATIONS) or len(NOMINATIONS) != 4
            or set(NOMINATIONS.values()) != set(REGIMES) - {'stationary'}):
        raise ValueError('require four new nominated changes and both inadequate-scope laws')
    return dict(learner=authenticate_learner(), sources={name: file_hash(ROOT / name) for name in SOURCES})


def lock():
    if read_json(LOCK) != manifest():
        raise ValueError('the registered families or frozen comparison changed')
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


def qualify(output):
    authenticate_learner()
    with patch.multiple(template, TASKS=TASKS, FAMILIES=FAMILIES):
        template.check_protection()
    tasks.neutral_equivalence()
    output.mkdir(parents=True, exist_ok=True)
    write_csv(output / QUALIFICATION[0], qualification.headroom(import_module(__name__)))
    write_csv(output / QUALIFICATION[1], list(tasks.payout_check()))
    write_csv(output / QUALIFICATION[2], list(tasks.masked_reentry()))


def canonical(row):
    return json.dumps(row, sort_keys=True, separators=(',', ':'), allow_nan=False).encode()


def engineering(output, workers):
    authenticate_learner()
    identities = tuple((family, law, study.ENGINEERING) for family in FAMILIES for law in regimes(family))
    digests = {}
    with ProcessPoolExecutor(max_workers=workers) as pool:
        for (family, law, _), row in zip(identities, pool.map(partial(study.evaluate_case, __name__), identities), strict=True):
            if any(trace.get('paid_loss') or trace.get('scope_failure') for trace in row['arms'].values()):
                raise ValueError('the engineering trace must preserve the protected interface')
            digests[f'{family}:{law}'] = sha256(canonical(row)).hexdigest()
    write_json(output, digests)


def verify_engineering(directory):
    digests = {}
    for job in matrix(1):
        family, law = job['task'], job['law']
        lines = gzip.decompress((directory / f'{family}-{law}-0.jsonl.gz').read_bytes()).splitlines()
        line, = lines
        row = json.loads(line)
        if (row['family'], row['law'], row['draw']) != (family, law, study.ENGINEERING):
            raise ValueError('the archived engineering trace must preserve the reserved identity')
        digests[f'{family}:{law}'] = sha256(line).hexdigest()
    if digests != read_json(FIXTURE):
        raise ValueError('the hosted engineering stream differs from the sealed fixture')


if __name__ == '__main__':
    cli = argparse.ArgumentParser(description=__doc__)
    commands = cli.add_subparsers(dest='command', required=True)
    commands.add_parser('seal')
    commands.add_parser('matrix')
    qual = commands.add_parser('qualify')
    qual.add_argument('--output', type=Path, required=True)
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
    external = import_module(__spec__.name)
    if action == 'seal':
        write_json(LOCK, manifest())
    elif action == 'matrix':
        print(json.dumps(dict(include=matrix())))
    elif action == 'qualify':
        external.qualify(**args)
    elif action == 'fixture':
        external.engineering(**args)
    elif action == 'check-engineering':
        verify_engineering(**args)
    else:
        with external.registration():
            (study.harness.generate if action == 'generate' else study.harness.assemble)(**args)
