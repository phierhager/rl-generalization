"""Authenticate live event-order services before selecting any new mechanisms."""

import argparse
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

from confirmatory.study import file_hash, read_csv, read_json, write_csv, write_json
from wide_transfer import live_event_order_development as development
from wide_transfer import live_event_order_runner as runner
from wide_transfer import live_report_group_external as prior
from wide_transfer import protected_event_order_query_report as disclosed
from wide_transfer.verify import ROOT


BASE = 'live-event-order'
LOCK = ROOT/f'wide_transfer/{BASE}-learner-lock.json'
FIXTURE = ROOT/f'wide_transfer/{BASE}-engineering.csv'
DEVELOPMENT_RECEIPT = 'wide_transfer/event-order-query-development-verification.json'
EXTERNAL_RECEIPT = 'wide_transfer/live-report-group-external-verification.json'
SOURCES = ('WIDE_TRANSFER_LIVE_EVENT_ORDER_FREEZE.md', f'.github/workflows/wide-transfer-{BASE}-freeze.yml',
           FIXTURE.relative_to(ROOT).as_posix(), 'wide_transfer/live_event_order_development.py',
           'wide_transfer/live_event_order_runner.py', 'wide_transfer/verify_live_event_order.py',
           'wide_transfer/checked_event_order.py', 'wide_transfer/protected_event_order_queries.py',
           'wide_transfer/live_report_group_development.py', DEVELOPMENT_RECEIPT, EXTERNAL_RECEIPT)


def manifest():
    rows = read_csv(FIXTURE)
    primary = [row for row in rows if row['arm']==runner.PRIMARY]
    cases = len(tuple(development.engineering()))
    if (len(primary) != cases or len(rows) != cases * len(runner.ARMS)
            or not any(int(row['ordered_queries'] or 0) for row in primary)
            or not any(int(row['ordered_approvals'] or 0) for row in rows)
            or not all(any(row['arm'] == arm and int(row['event_backed_approvals'] or 0) for row in rows)
                       for arm in (runner.FIXED, runner.PRIMARY))
            or any(row['paid']=='True' or row['scope']=='True' for row in rows)
            or sum(row['refused']=='True' for row in primary) != 4
            or any(row['refused']=='True' and row['spent']!='0' for row in rows)):
        raise ValueError('the disclosed engineering must exercise ordered admission and zero-spend refusal')
    development_receipt = read_json(ROOT/DEVELOPMENT_RECEIPT)
    external_receipt = read_json(ROOT/EXTERNAL_RECEIPT)
    disclosed_lock, prior_lock = disclosed.lock(), prior.lock()
    if (development_receipt['registration'] != disclosed_lock or development_receipt['exact_replays'] != len(disclosed.study.DRAWS)+1
            or external_receipt['registration'] != prior_lock or external_receipt['byte_exact'] != external_receipt['histories']):
        raise ValueError('require independently reproduced source evidence before freezing this learner')
    return dict(primary=runner.PRIMARY, engineering=development.ENGINEERING, held_out_draws=list(runner.DRAWS),
                disclosed=disclosed_lock, prior_external=prior_lock, sources={name: file_hash(ROOT/name) for name in SOURCES})


def lock():
    if read_json(LOCK) != manifest():
        raise ValueError('the sealed live event-order learner or scorer changed')
    return file_hash(LOCK)


def hosted(output, workers):
    signature = lock()
    output.mkdir(parents=True, exist_ok=True)
    with ProcessPoolExecutor(max_workers=workers) as pool:
        rows = [row for batch in pool.map(development.evaluate, development.engineering()) for row in batch]
    fixture = output/'engineering.csv'
    write_csv(fixture, rows)
    if fixture.read_bytes() != FIXTURE.read_bytes():
        raise ValueError('the hosted learner must reproduce all matched engineering traces')
    write_json(output/'learner.json', dict(learner=signature, primary=runner.PRIMARY, engineering_sha256=file_hash(fixture),
                                          histories=len(tuple(development.engineering())), arm_records=len(rows)))


if __name__ == '__main__':
    cli = argparse.ArgumentParser(description=__doc__)
    options = cli.add_mutually_exclusive_group(required=True)
    options.add_argument('--seal', action='store_true')
    options.add_argument('--output', type=Path)
    cli.add_argument('--workers', type=int, default=4)
    args = cli.parse_args()
    if args.seal:
        write_json(LOCK, manifest())
        print(lock())
    else:
        hosted(args.output, args.workers)
