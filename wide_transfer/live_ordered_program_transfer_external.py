"""Register new assessment families after authenticating the frozen ordered learner."""

import argparse
from concurrent.futures import ProcessPoolExecutor
from contextlib import contextmanager
from functools import partial
import gzip
from importlib import import_module
from itertools import product
import json
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

from confirmatory.study import file_hash, read_json, write_csv, write_json
from wide_transfer import live_ordered_program_transfer_external_tasks as tasks
from wide_transfer import live_ordered_program_transfer_runner as runner
from wide_transfer import public_cue_transfer_external_panel as template
from wide_transfer import verify_live_ordered_program_transfer_freeze as frozen
from wide_transfer.envelope_panel import Family, OUTSIDE
from wide_transfer.panel import REGIMES
from wide_transfer.verified_native_routing_support import signature
from wide_transfer.verify import ROOT


BASE = 'live-ordered-program-transfer-external'
LOCK = ROOT / f'wide_transfer/{BASE}-lock.json'
FIXTURE = ROOT / f'wide_transfer/{BASE}-engineering.json'
HOSTED = ROOT / f'wide_transfer/{BASE}-hosted-learner.json'
RECEIPT = ROOT / f'wide_transfer/{BASE}-seal-receipt.json'
FREEZE_RUN = 50652536410
FREEZE_COMMIT = 'c3f0b08c377e10ecb98e82971c93e32e9a21141a'
QUALIFICATION = tuple(f'{BASE}-{name}.csv' for name in ('headroom', 'payout-check', 'objective-witness'))
SOURCES = (
    'WIDE_TRANSFER_LIVE_ORDERED_PROGRAM_TRANSFER_EXTERNAL.md',
    f'.github/workflows/wide-transfer-{BASE}.yml',
    'wide_transfer/live_ordered_program_transfer_external.py',
    'wide_transfer/live_ordered_program_transfer_external_tasks.py',
    *(path.relative_to(ROOT).as_posix() for path in (FIXTURE, HOSTED, RECEIPT)),
    *(f'wide_transfer/{name}' for name in QUALIFICATION),
)
TASKS, NOMINATIONS, REFUSAL = tasks.TASKS, tasks.NOMINATIONS, tasks.REFUSAL
FAMILIES = {name: Family(task.horizon, task.baseline, name != REFUSAL) for name, task in TASKS.items()}
reference, witness = template.reference, template.witness
study = SimpleNamespace(ENGINEERING=runner.ENGINEERING, DRAWS=runner.DRAWS, SHARDS=runner.SHARDS,
                        ARMS=runner.ARMS, PRIMARY=runner.PRIMARY, evaluate_case=runner.evaluate_case, harness=runner.harness)


class Episodes(template.Episodes):
    def __init__(self, family, law, switch, seed):
        with patch.multiple(template, TASKS=TASKS, FAMILIES=FAMILIES):
            super().__init__(family, law, switch, seed)


def ceiling(family, _law):
    return TASKS[family].ceiling


def regimes(family):
    return (*REGIMES, 'aliased', 'misdirected') if FAMILIES[family].qualified else OUTSIDE


def check_protection():
    with patch.multiple(template, TASKS=TASKS, FAMILIES=FAMILIES):
        template.check_protection()


def authenticate():
    registration, artifact = frozen.lock(), read_json(RECEIPT)
    count = len(frozen.CASES)
    expected = dict(registration=registration, fixture_sha256=file_hash(frozen.FIXTURE), arms=list(runner.ARMS),
                    histories=count, records=count * len(runner.ARMS))
    if (read_json(HOSTED) != expected or artifact['run'] != FREEZE_RUN or artifact['commit'] != FREEZE_COMMIT
            or artifact['registration'] != registration or artifact['hosted'] != file_hash(HOSTED)
            or artifact['artifact'] <= 0 or len(artifact['archive_sha256']) != 64):
        raise ValueError('first-assessment selection requires the authenticated hosted learner freeze')
    return registration


def manifest():
    if (set(FAMILIES) != set(NOMINATIONS) | {REFUSAL} or len(NOMINATIONS) != 4
            or set(NOMINATIONS.values()) != set(REGIMES) - {'stationary'}):
        raise ValueError('register four distinct nominated edits and both unattested-scope controls')
    return dict(learner=authenticate(), sources={name: file_hash(ROOT / name) for name in SOURCES})


def lock():
    if read_json(LOCK) != manifest():
        raise ValueError('the frozen learner, task roster or qualification receipts changed')
    return file_hash(LOCK)


def roster(family, law, shard, engineering=False):
    if family not in FAMILIES or law not in regimes(family) or not 0 <= shard < study.SHARDS:
        raise ValueError('choose a registered family, law and shard')
    draws = (study.ENGINEERING,) if engineering else study.DRAWS[shard::study.SHARDS]
    return [(family, law, draw) for draw in draws]


def matrix(shards=study.SHARDS):
    lock()
    return [dict(task=family, law=law, shard=shard) for family in FAMILIES for law, shard in product(regimes(family), range(shards))]


@contextmanager
def registration():
    panel = import_module(__name__)
    trial = SimpleNamespace(FAMILIES={name: SimpleNamespace(MEMORY_FAMILY=name) for name in FAMILIES},
                            ARMS=study.ARMS, matrix=matrix, case=partial(runner.evaluate_case, panel.__name__))
    with patch.multiple(study.harness, SHARDS=study.SHARDS, trial=trial, seal=lock, roster=roster,
                        cell=partial(runner.cell, panel), verdict=partial(runner.verdict, panel)):
        yield


def qualify(output):
    authenticate()
    panel = import_module(__name__)
    output.mkdir(parents=True, exist_ok=True)
    for name, table in zip(QUALIFICATION, runner.qualify(panel), strict=True):
        write_csv(output / name, table)


def fixture(output, workers):
    authenticate()
    identities = [(family, law, study.ENGINEERING) for family in FAMILIES for law in regimes(family)]
    with ProcessPoolExecutor(max_workers=workers) as pool:
        rows = pool.map(partial(runner.evaluate_case, __name__), identities)
        write_json(output, {f"{row['family']}:{row['law']}": signature(row) for row in rows})


def verify_engineering(directory):
    results = {}
    for job in matrix(1):
        family, law = job['task'], job['law']
        with gzip.open(directory / f'{family}-{law}-0.jsonl.gz', 'rt', encoding='utf-8') as stream:
            line, = stream
        row = json.loads(line)
        if (row['family'], row['law'], row['draw']) != (family, law, study.ENGINEERING):
            raise ValueError('the engineering row must have its reserved identity')
        if any(trace.get('paid_loss') or trace.get('scope_failure') for trace in row['arms'].values()):
            raise ValueError('engineering must preserve the protected task interface')
        if family == REFUSAL and any(not trace['refused'] or trace['spent'] for trace in row['arms'].values()):
            raise ValueError('unattested controls must decline before interaction')
        results[f'{family}:{law}'] = signature(row)
    if results != read_json(FIXTURE):
        raise ValueError('hosted engineering must reproduce every reserved trace')


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest='command', required=True)
    commands.add_parser('seal')
    commands.add_parser('matrix')
    commands.add_parser('qualify').add_argument('--output', type=Path, required=True)
    engineering = commands.add_parser('fixture')
    engineering.add_argument('--output', type=Path, required=True)
    engineering.add_argument('--workers', type=int, default=4)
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
    verify = commands.add_parser('verify')
    verify.add_argument('--sources', type=Path, required=True)
    verify.add_argument('--report', type=Path)
    verify.add_argument('--output', type=Path, required=True)
    verify.add_argument('--workers', type=int, default=4)

    design = import_module(__spec__.name)
    options = vars(parser.parse_args())
    action = options.pop('command')
    if action == 'seal':
        write_json(design.LOCK, design.manifest())
        print(design.lock())
    elif action == 'matrix':
        print(json.dumps(dict(include=design.matrix())))
    elif action == 'qualify':
        design.qualify(**options)
    elif action == 'fixture':
        design.fixture(**options)
    elif action == 'verify':
        from wide_transfer import verify_live_inventory_scope_transfer_external_report as audit

        options['sources'] = read_json(options['sources'])
        options['report'] = read_json(options['report']) if options['report'] else None
        with patch.object(audit, 'design', design):
            audit.verify(**options)
    else:
        with design.registration():
            operation = design.study.harness.generate if action == 'generate' else design.study.harness.assemble
            operation(**options)


if __name__ == '__main__':
    main()
