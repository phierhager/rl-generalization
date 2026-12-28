"""Seal the live frame-memory learner and scorer before selecting new mechanisms."""

import argparse
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

from confirmatory.study import file_hash, read_csv, read_json, write_csv, write_json
from wide_transfer import live_event_order_external as preceding
from wide_transfer import live_frame_memory_development as development
from wide_transfer import live_frame_memory_runner as runner
from wide_transfer import protected_frame_memory_report as disclosed
from wide_transfer.verify import ROOT


BASE = 'live-frame-memory'
LOCK = ROOT / f'wide_transfer/{BASE}-learner-lock.json'
FIXTURE = ROOT / f'wide_transfer/{BASE}-engineering.csv'
DEVELOPMENT_RECEIPT = 'wide_transfer/frame-memory-development-verification.json'
EXTERNAL_RECEIPT = 'wide_transfer/live-event-order-external-verification.json'
SOURCES = ('WIDE_TRANSFER_LIVE_FRAME_MEMORY_FREEZE.md', f'.github/workflows/wide-transfer-{BASE}-freeze.yml',
           FIXTURE.relative_to(ROOT).as_posix(), 'wide_transfer/checked_frame_memory.py',
           'wide_transfer/live_frame_memory_development.py', 'wide_transfer/live_frame_memory_runner.py',
           'wide_transfer/verify_live_frame_memory.py', 'wide_transfer/live_event_order_development.py',
           'wide_transfer/observed_dynamics_service.py', DEVELOPMENT_RECEIPT, EXTERNAL_RECEIPT)


def manifest():
    rows = read_csv(FIXTURE)
    cases = tuple(development.engineering())
    expected = {(family, law, draw, namespace, arm) for _, (family, law, draw), namespace in cases for arm in runner.ARMS}
    actual = {(row['family'], row['law'], int(row['draw']), row['namespace'], row['arm']) for row in rows}
    primary = [row for row in rows if row['arm'] == runner.PRIMARY]
    regression = [row for row in primary if row['namespace'] == preceding.study.NAMESPACE]
    if (len(rows) != len(expected) or actual != expected
            or not any(int(row['framed_repairs'] or 0) for row in primary)
            or len(regression) != len(development.REGRESSION)
            or any(float(row['final']) != 0 or int(row['pressure_declines']) < 1 for row in regression)
            or any(row['paid'] == 'True' or row['scope'] == 'True' for row in rows)
            or sum(row['refused'] == 'True' for row in primary) != 2
            or any(row['refused'] == 'True' and row['spent'] != '0' for row in rows)):
        raise ValueError('require exact framed repair, pressure regressions and zero-spend refusal before selection')
    development_receipt, external_receipt = (read_json(ROOT / name) for name in (DEVELOPMENT_RECEIPT, EXTERNAL_RECEIPT))
    old_lock, development_lock = preceding.lock(), disclosed.lock()
    if (development_receipt['registration'] != development_lock or development_receipt['exact_replays'] != len(disclosed.study.DRAWS)+1
            or external_receipt['registration'] != old_lock or external_receipt['byte_exact'] != external_receipt['histories']):
        raise ValueError('require both independent reports before freezing the learner and scorer')
    return dict(primary=runner.PRIMARY, engineering=development.ENGINEERING, held_out_draws=list(runner.DRAWS),
                disclosed=development_lock, prior_external=old_lock, sources={name: file_hash(ROOT / name) for name in SOURCES})


def lock():
    if read_json(LOCK) != manifest():
        raise ValueError('the sealed frame-memory learner or scorer changed')
    return file_hash(LOCK)


def hosted(output, workers):
    signature = lock()
    output.mkdir(parents=True, exist_ok=True)
    cases = tuple(development.engineering())
    with ProcessPoolExecutor(max_workers=workers) as pool:
        rows = [row for batch in pool.map(development.evaluate, cases) for row in batch]
    fixture = output / 'engineering.csv'
    write_csv(fixture, rows)
    if fixture.read_bytes() != FIXTURE.read_bytes():
        raise ValueError('the hosted learner must reproduce all matched engineering traces')
    write_json(output / 'learner.json', dict(learner=signature, primary=runner.PRIMARY, engineering_sha256=file_hash(fixture),
                                            histories=len(cases), arm_records=len(rows)))


if __name__ == '__main__':
    cli = argparse.ArgumentParser(description=__doc__)
    action = cli.add_mutually_exclusive_group(required=True)
    action.add_argument('--seal', action='store_true')
    action.add_argument('--output', type=Path)
    cli.add_argument('--workers', type=int, default=4)
    args = cli.parse_args()
    if args.seal:
        write_json(LOCK, manifest())
        print(lock())
    else:
        hosted(args.output, args.workers)
