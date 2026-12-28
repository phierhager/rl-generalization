"""Register first-assessment tasks after the authenticated portable learner freeze."""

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
from wide_transfer import evidence_selected_qualification as qualification
from wide_transfer import live_action_memory_external_tasks as payout
from wide_transfer import live_inferred_complete_programs as learner
from wide_transfer import live_inferred_complete_programs_external_tasks as tasks
from wide_transfer import objective_witness_transport, public_cue_transfer_external_panel as template
from wide_transfer import verify_live_inferred_complete_programs_freeze as frozen
from wide_transfer.envelope_panel import Family, OUTSIDE
from wide_transfer.panel import REGIMES
from wide_transfer.verified_native_routing_support import signature
from wide_transfer.verify import ROOT


BASE = 'live-inferred-complete-programs-external'
LOCK = ROOT / f'wide_transfer/{BASE}-lock.json'
FIXTURE = ROOT / f'wide_transfer/{BASE}-engineering.json'
HOSTED = ROOT / f'wide_transfer/{BASE}-hosted-learner.json'
RECEIPT = ROOT / f'wide_transfer/{BASE}-seal-receipt.json'
FREEZE_RUN = 50638001075
FREEZE_COMMIT = '80b5d12db5779534ca5a9934efb74ccd09e77028'
QUALIFICATION = tuple(f'{BASE}-{kind}.csv' for kind in ('headroom', 'payout-check', 'objective-witness'))
SOURCES = (
    'WIDE_TRANSFER_LIVE_INFERRED_COMPLETE_PROGRAMS_EXTERNAL.md',
    f'.github/workflows/wide-transfer-{BASE}.yml',
    'wide_transfer/live_inferred_complete_programs_external.py',
    'wide_transfer/live_inferred_complete_programs_external_tasks.py',
    *(path.relative_to(ROOT).as_posix() for path in (FIXTURE, HOSTED, RECEIPT)),
    *(f'wide_transfer/{name}' for name in QUALIFICATION),
)
TASKS, NOMINATIONS, REFUSAL = tasks.TASKS, tasks.NOMINATIONS, tasks.REFUSAL
FAMILIES = {name: Family(task.horizon, task.baseline, name != REFUSAL) for name, task in TASKS.items()}
reference, witness = template.reference, template.witness


class Episodes(template.Episodes):
    def __init__(self, family, law, switch, seed):
        with patch.multiple(template, TASKS=TASKS, FAMILIES=FAMILIES):
            super().__init__(family, law, switch, seed)


def ceiling(family, _law):
    return TASKS[family].ceiling


def regimes(family):
    return qualification.LAWS if FAMILIES[family].qualified else OUTSIDE


def authenticate():
    registration, artifact = frozen.lock(), read_json(RECEIPT)
    count = len(frozen.CASES) * len(frozen.ENGINEERING)
    expected = dict(registration=registration, arms=list(learner.ARMS), histories=count,
                    records=count * len(learner.ARMS), fixture_sha256=file_hash(frozen.FIXTURE))
    if (read_json(HOSTED) != expected or artifact['run'] != FREEZE_RUN or artifact['commit'] != FREEZE_COMMIT
            or artifact['registration'] != registration or artifact['hosted'] != file_hash(HOSTED)
            or artifact['artifact'] <= 0 or len(artifact['archive_sha256']) != 64):
        raise ValueError('first-assessment qualification requires the authenticated learner freeze')
    return registration


def evaluate_case(panel, identity):
    return learner.evaluate(import_module(panel), identity)


study = SimpleNamespace(ENGINEERING=frozen.ASSESS_ENGINEERING, DRAWS=frozen.DRAWS, SHARDS=frozen.SHARDS,
                        ARMS=learner.ARMS, PRIMARY=learner.PRIMARY, evaluate_case=evaluate_case, harness=learner.harness)


def manifest():
    if (set(FAMILIES) != set(NOMINATIONS) | {REFUSAL} or len(NOMINATIONS) != 4
            or set(NOMINATIONS.values()) != set(REGIMES) - {'stationary'}):
        raise ValueError('register four distinct nominated edits and both scope refusals')
    return dict(learner=authenticate(), sources={name: file_hash(ROOT / name) for name in SOURCES})


def lock():
    if read_json(LOCK) != manifest():
        raise ValueError('the tasks, witness checks or frozen learner changed after registration')
    return file_hash(LOCK)


def roster(family, law, shard, engineering=False):
    if family not in FAMILIES or law not in regimes(family) or not 0 <= shard < study.SHARDS:
        raise ValueError('select a registered law and shard')
    draws = (study.ENGINEERING,) if engineering else study.DRAWS[shard::study.SHARDS]
    return [(family, law, draw) for draw in draws]


def matrix(shards=study.SHARDS):
    lock()
    return [dict(task=family, law=law, shard=shard) for family in FAMILIES for law, shard in product(regimes(family), range(shards))]


@contextmanager
def registration():
    panel = import_module(__name__)
    with learner.registration(panel), patch.object(study.harness.trial, 'case', partial(evaluate_case, panel.__name__)):
        yield


def qualify(output):
    authenticate()
    panel = import_module(__name__)
    with patch.multiple(template, TASKS=TASKS, FAMILIES=FAMILIES):
        template.check_protection()
    with patch.multiple(payout, TASKS=TASKS, NOMINATIONS=NOMINATIONS):
        uniforms = list(payout.payout_check(panel))
    goal_family, = (family for family, law in NOMINATIONS.items() if law == 'objective')
    goal = objective_witness_transport.qualify(panel, goal_family, learner.NAMESPACE)
    output.mkdir(parents=True, exist_ok=True)
    for name, table in zip(QUALIFICATION, (qualification.headroom(panel), uniforms, [goal]), strict=True):
        write_csv(output / name, table)


def fixture(output, workers):
    authenticate()
    identities = [(family, law, study.ENGINEERING) for family in FAMILIES for law in regimes(family)]
    with ProcessPoolExecutor(max_workers=workers) as pool:
        rows = pool.map(partial(evaluate_case, __name__), identities)
        write_json(output, {f"{row['family']}:{row['law']}": signature(row) for row in rows})


def verify_engineering(directory):
    results = {}
    for job in matrix(1):
        family, law = job['task'], job['law']
        with gzip.open(directory / f'{family}-{law}-0.jsonl.gz', 'rt', encoding='utf-8') as file:
            line, = file
        row = json.loads(line)
        if (row['family'], row['law'], row['draw']) != (family, law, study.ENGINEERING):
            raise ValueError('the engineering source must have its reserved identity')
        if any(trace.get('paid_loss') or trace.get('scope_failure') for trace in row['arms'].values()):
            raise ValueError('the original protected scope must hold in every engineering case')
        if family == REFUSAL and any(not trace['refused'] or trace['spent'] for trace in row['arms'].values()):
            raise ValueError('an unattested control must refuse with zero charge before exploration')
        results[f'{family}:{law}'] = signature(row)
    if results != read_json(FIXTURE):
        raise ValueError('hosted engineering must reproduce all independently reserved traces')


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
    args = vars(parser.parse_args())
    action = args.pop('command')
    if action == 'seal':
        write_json(design.LOCK, design.manifest())
        print(design.lock())
    elif action == 'matrix':
        print(json.dumps(dict(include=design.matrix())))
    elif action == 'qualify':
        design.qualify(**args)
    elif action == 'fixture':
        design.fixture(**args)
    elif action == 'verify':
        from wide_transfer import verify_live_inventory_scope_transfer_external_report as audit

        args['sources'] = read_json(args['sources'])
        args['report'] = read_json(args['report']) if args['report'] else None
        with patch.object(audit, 'design', design):
            audit.verify(**args)
    else:
        with design.registration():
            operation = design.study.harness.generate if action == 'generate' else design.study.harness.assemble
            operation(**args)


if __name__ == '__main__':
    main()
