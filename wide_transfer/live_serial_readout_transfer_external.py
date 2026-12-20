"""Register the independently qualified external serial-readout comparison."""

import argparse
from concurrent.futures import ProcessPoolExecutor
from functools import partial
import gzip
from importlib import import_module
from itertools import product
import json
from pathlib import Path
from unittest.mock import patch

from confirmatory.study import file_hash, read_json, write_csv, write_json
from wide_transfer import evidence_selected_qualification as qualification
from wide_transfer import live_action_memory_external_tasks as payout
from wide_transfer import live_serial_readout_transfer_external_tasks as tasks
from wide_transfer import live_serial_readout_transfer_runner as study
from wide_transfer import objective_witness_transport
from wide_transfer import public_cue_transfer_external_panel as template
from wide_transfer import verify_live_serial_readout_freeze as frozen
from wide_transfer.envelope_panel import Family, OUTSIDE
from wide_transfer.panel import REGIMES
from wide_transfer.verified_native_routing_support import signature
from wide_transfer.verify import ROOT


BASE = 'live-serial-readout-transfer-external'
LOCK = ROOT / f'wide_transfer/{BASE}-lock.json'
FIXTURE = ROOT / f'wide_transfer/{BASE}-engineering.json'
HOSTED = ROOT / f'wide_transfer/{BASE}-hosted-learner.json'
RECEIPT = ROOT / f'wide_transfer/{BASE}-seal-receipt.json'
FREEZE_RUN = 50594930894
FREEZE_COMMIT = 'c491671f0d08f0c470002ab4ea23ef77b73ba40f'
QUALIFICATION = tuple(f'{BASE}-{kind}.csv' for kind in ('headroom', 'payout-check', 'objective-witness'))
SOURCES = (
    'WIDE_TRANSFER_LIVE_SERIAL_READOUT_TRANSFER_EXTERNAL.md',
    f'.github/workflows/wide-transfer-{BASE}.yml',
    'wide_transfer/live_serial_readout_transfer_external.py',
    'wide_transfer/live_serial_readout_transfer_external_tasks.py',
    'wide_transfer/objective_witness_transport.py',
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
    registration, archive = frozen.lock(), read_json(RECEIPT)
    expected = dict(registration=registration, arms=list(study.ARMS), histories=len(frozen.live.CASES),
                    records=2 * len(frozen.live.CASES), fixture_sha256=file_hash(frozen.FIXTURE))
    if (read_json(HOSTED) != expected or archive['run'] != FREEZE_RUN or archive['commit'] != FREEZE_COMMIT
            or archive['registration'] != registration or archive['hosted'] != file_hash(HOSTED)
            or archive['artifact'] <= 0 or len(archive['archive_sha256']) != 64):
        raise ValueError('the hosted serial learner seal must authenticate before external qualification')
    return registration


def manifest():
    if (set(FAMILIES) != set(NOMINATIONS) | {REFUSAL} or len(NOMINATIONS) != 4
            or set(NOMINATIONS.values()) != set(REGIMES) - {'stationary'}):
        raise ValueError('require a distinct nominee for every edit and a declared refusal control')
    return dict(learner=authenticate(), sources={name: file_hash(ROOT / name) for name in SOURCES})


def lock():
    if read_json(LOCK) != manifest():
        raise ValueError('the externally registered tasks or source qualification changed')
    return file_hash(LOCK)


def roster(family, law, shard, engineering=False):
    if family not in FAMILIES or law not in regimes(family) or not 0 <= shard < study.SHARDS:
        raise ValueError('select a registered external law and shard')
    draws = (study.ENGINEERING,) if engineering else study.DRAWS[shard::study.SHARDS]
    return [(family, law, draw) for draw in draws]


def matrix(shards=study.SHARDS):
    lock()
    return [dict(task=family, law=law, shard=shard)
            for family in FAMILIES for law, shard in product(regimes(family), range(shards))]


def registration():
    return study.registration(import_module(__name__))


def qualify(output):
    authenticate()
    panel = import_module(__name__)
    with patch.multiple(template, TASKS=TASKS, FAMILIES=FAMILIES):
        template.check_protection()
    with patch.multiple(payout, TASKS=TASKS, NOMINATIONS=NOMINATIONS):
        using_uniform = list(payout.payout_check(panel))
    family, = (name for name, law in NOMINATIONS.items() if law == 'objective')
    cross = objective_witness_transport.qualify(panel, family, study.NAMESPACE)
    output.mkdir(parents=True, exist_ok=True)
    for name, table in zip(QUALIFICATION, (qualification.headroom(panel), using_uniform, [cross]), strict=True):
        write_csv(output / name, table)


def fixture(output, workers):
    authenticate()
    identities = [(family, law, study.ENGINEERING) for family in FAMILIES for law in regimes(family)]
    with ProcessPoolExecutor(max_workers=workers) as executor:
        rows = executor.map(partial(study.evaluate_case, __name__), identities)
        digests = {f"{row['family']}:{row['law']}": signature(row) for row in rows}
    write_json(output, digests)


def verify_engineering(directory):
    digests = {}
    for job in matrix(1):
        family, law = job['task'], job['law']
        with gzip.open(directory / f'{family}-{law}-0.jsonl.gz', 'rt', encoding='utf-8') as file:
            line, = file
        row = json.loads(line)
        if (row['family'], row['law'], row['draw']) != (family, law, study.ENGINEERING):
            raise ValueError('the engineering archive must retain each independently reserved identity')
        if any(trace.get('paid_loss') or trace.get('scope_failure') for trace in row['arms'].values()):
            raise ValueError('engineering must preserve the protected scope')
        digests[f'{family}:{law}'] = signature(row)
    if digests != read_json(FIXTURE):
        raise ValueError('hosted engineering did not reproduce the sealed fixture')


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest='command', required=True)
    commands.add_parser('seal')
    commands.add_parser('matrix')
    commands.add_parser('qualify').add_argument('--output', type=Path, required=True)
    build = commands.add_parser('fixture')
    build.add_argument('--output', type=Path, required=True)
    build.add_argument('--workers', type=int, default=4)
    commands.add_parser('check-engineering').add_argument('--directory', type=Path, required=True)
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
    verify.add_argument('--report', type=Path, required=True)
    verify.add_argument('--output', type=Path, required=True)
    verify.add_argument('--workers', type=int, default=4)
    kwargs = vars(parser.parse_args())
    action = kwargs.pop('command')
    panel = import_module(__spec__.name)
    if action == 'seal':
        write_json(LOCK, panel.manifest())
        print(panel.lock())
    elif action == 'matrix':
        print(json.dumps(dict(include=panel.matrix())))
    elif action in ('qualify', 'fixture', 'check-engineering'):
        operation = panel.verify_engineering if action == 'check-engineering' else getattr(panel, action)
        operation(**kwargs)
    elif action == 'verify':
        from wide_transfer import verify_live_inventory_scope_transfer_external_report as audit

        kwargs['sources'] = read_json(kwargs['sources'])
        kwargs['report'] = read_json(kwargs['report'])
        with patch.object(audit, 'design', panel):
            audit.verify(**kwargs)
    else:
        with panel.registration():
            operation = study.harness.generate if action == 'generate' else study.harness.assemble
            operation(**kwargs)
