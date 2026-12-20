"""Freeze the disclosed live serial offer before choosing external environments."""

import argparse
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

from confirmatory.study import file_hash, read_json, write_csv, write_json
from wide_transfer import casting_objective_conflict_development as preceding
from wide_transfer import live_inventory_scope_transfer_external as previous
from wide_transfer import live_serial_readout_development as live
from wide_transfer import live_serial_readout_transfer_runner as study
from wide_transfer.verify import ROOT


BASE = 'live-serial-readout-transfer'
LOCK = ROOT / f'wide_transfer/{BASE}-learner-lock.json'
FIXTURE = ROOT / f'wide_transfer/{BASE}-engineering.csv'
PRECEDING = 'wide_transfer/casting-objective-conflict-development-verification.json'
SOURCES = (
    'WIDE_TRANSFER_LIVE_SERIAL_READOUT_FREEZE.md',
    f'.github/workflows/wide-transfer-{BASE}-freeze.yml',
    'wide_transfer/verify_live_serial_readout_freeze.py',
    'wide_transfer/live_serial_readout_development.py',
    'wide_transfer/live_serial_readout_transfer_runner.py',
    'wide_transfer/checked_serial_readout_development.py',
    'confirmatory/requirements-core.txt',
    'wide_transfer/recurrent-replication-native-requirements.txt',
    'wide_transfer/readout-boundary-native-requirements.txt',
    'wide_transfer/renewal-readout-native-requirements.txt',
    'wide_transfer/guarded-native-requirements.txt',
    FIXTURE.relative_to(ROOT).as_posix(), PRECEDING,
)


def manifest():
    verified = read_json(ROOT / PRECEDING)
    if (verified['registration'] != preceding.lock() or verified['shards'] != 64
            or verified['matched_draws'] != 2048 or verified['byte_exact'] != verified['histories']):
        raise ValueError('require authenticated completion of the casting-conflict experiment')
    return dict(preceding_registration=verified['registration'], preceding_report=verified['report_sha256'],
                inventory=previous.authenticate_learner(), arms=[live.CONTROL, live.PRIMARY],
                engineering=live.RESERVED, cases=[list(case) for case in live.CASES],
                next_first_draw=study.DRAWS[0], next_last_draw=study.DRAWS[-1], next_engineering=study.ENGINEERING,
                next_shards=study.SHARDS, sources={name: file_hash(ROOT / name) for name in SOURCES})


def lock():
    if read_json(LOCK) != manifest():
        raise ValueError('the checked serial offer or its external plan changed after freezing')
    return file_hash(LOCK)


def build(directory, workers):
    directory.mkdir(parents=True, exist_ok=True)
    live.roundtrip()
    with ProcessPoolExecutor(max_workers=workers) as executor:
        arms = [row for pair in executor.map(live.measure, ((case, live.RESERVED) for case in live.CASES))
                for row in pair]
    if (not any(row.get('fresh_serial', 0) and row.get('serial_at_final') for row in arms)
            or any(row.get('paid') or row.get('scope') for row in arms)
            or any(not row['refused'] or row['spent'] for row in arms if row['family'] == live.panel.REFUSAL)):
        raise ValueError('the reserved run must exercise fresh serial admission and zero-spend refusal')
    pathname = directory / FIXTURE.name
    write_csv(pathname, arms)
    return pathname


def verify(directory, workers):
    registration = lock()
    produced = build(directory, workers)
    if file_hash(produced) != file_hash(FIXTURE):
        raise ValueError('the hosted serial learner must reproduce the reserved traces')
    write_json(directory / 'learner.json', dict(registration=registration, arms=[live.CONTROL, live.PRIMARY],
                                                 histories=len(live.CASES), records=2 * len(live.CASES),
                                                 fixture_sha256=file_hash(produced)))


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    action = parser.add_mutually_exclusive_group(required=True)
    action.add_argument('--seal', action='store_true')
    action.add_argument('--fixture', type=Path)
    action.add_argument('--output', type=Path)
    parser.add_argument('--workers', type=int, default=4)
    args = parser.parse_args()
    if args.seal:
        write_json(LOCK, manifest())
        print(lock())
    elif args.fixture:
        build(args.fixture, args.workers)
    else:
        verify(args.output, args.workers)
