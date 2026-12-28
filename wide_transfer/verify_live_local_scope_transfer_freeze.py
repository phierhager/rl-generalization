"""Authenticate the local-reference learner and scorer before selecting tasks."""

import argparse
from concurrent.futures import ProcessPoolExecutor
from hashlib import sha256
import json
from pathlib import Path

from confirmatory.study import file_hash, read_json, write_csv, write_json
from wide_transfer import live_local_history_scope_study as disclosed
from wide_transfer import live_local_scope_transfer_runner as runner
from wide_transfer import verify_live_checked_representation_freeze as predecessor
from wide_transfer.verify import ROOT


BASE = 'live-local-scope-transfer'
LOCK = ROOT / f'wide_transfer/{BASE}-learner-lock.json'
PREVIOUS = ROOT / f'wide_transfer/{disclosed.BASE}-verification.json'
FIXTURES = tuple(ROOT / f'wide_transfer/{BASE}-{file}' for file in (
    'engineering.csv', 'engineering-cells.csv', 'engineering-verdict.json'))
SOURCES = (
    'WIDE_TRANSFER_LIVE_LOCAL_SCOPE_TRANSFER_FREEZE.md',
    f'.github/workflows/wide-transfer-{BASE}-freeze.yml',
    'wide_transfer/verify_live_local_scope_transfer_freeze.py',
    'wide_transfer/live_local_scope_transfer_runner.py',
    'wide_transfer/approval_freshness_attribution.py',
    'wide_transfer/live_report_group_runner.py',
    'wide_transfer/observation_live_credit_runner.py',
    'wide_transfer/observation_refit_transfer_runner.py',
    *disclosed.SOURCE,
    *predecessor.SOURCES,
    *(file.relative_to(ROOT).as_posix() for file in (PREVIOUS, *FIXTURES)),
)


def cases():
    return [(job['task'], job['law'], runner.ENGINEERING) for job in disclosed.matrix(1)]


def manifest():
    earlier = read_json(PREVIOUS)
    if (earlier['registration'] != disclosed.lock() or earlier['shards'] != len(disclosed.matrix())
            or earlier['byte_exact'] != earlier['histories']
            or earlier['matched_draws'] != len(cases()) * len(disclosed.DRAWS)):
        raise ValueError('require the complete authenticated disclosed local-reference comparison')
    return dict(previous=earlier['registration'], prior_report_sha256=earlier['report_sha256'],
                primary=runner.PRIMARY, namespace=runner.NAMESPACE, engineering=runner.ENGINEERING,
                first_draw=runner.DRAWS[0], last_draw=runner.DRAWS[-1], shards=runner.SHARDS,
                sources={name: file_hash(ROOT / name) for name in SOURCES})


def lock():
    if read_json(LOCK) != manifest():
        raise ValueError('the local-reference learner or scorer changed after the freeze')
    return file_hash(LOCK)


def measure(identity):
    panel = disclosed.panel
    row = runner.evaluate_case(panel.__name__, identity)
    records = []
    for arm, trace in row['arms'].items():
        payload = json.dumps(trace, sort_keys=True, separators=(',', ':'), allow_nan=False).encode()
        records.append(dict(family=row['family'], law=row['law'], draw=row['draw'], arm=arm,
                            trace_sha256=sha256(payload).hexdigest(), spent=trace['spent']))
    return records, [runner.cell(panel, (row,), arm) for arm in runner.ARMS]


def build(output, workers):
    output.mkdir(parents=True, exist_ok=True)
    histories, cells = [], []
    with ProcessPoolExecutor(max_workers=workers) as pool:
        for records, statistics in pool.map(measure, cases()):
            histories.extend(records)
            cells.extend(statistics)
    for arm in (runner.WIDE, runner.PRIMARY):
        if not any(row['arm'] == arm and row.get('wider_nominated', 0) for row in cells):
            raise ValueError(f'the disclosed engineering histories must exercise the {arm} route')
    destinations = tuple(output / path.name for path in FIXTURES)
    write_csv(destinations[0], histories)
    write_csv(destinations[1], cells)
    write_json(destinations[2], runner.verdict(disclosed.panel, cells))
    return destinations


def hosted(output, workers):
    seal = lock()
    hashes = tuple(map(file_hash, build(output, workers)))
    if hashes != tuple(map(file_hash, FIXTURES)):
        raise ValueError('the hosted learner and scorer differ from the frozen engineering fixtures')
    write_json(output / 'learner.json', dict(learner=seal, primary=runner.PRIMARY, histories=len(cases()),
                                            arm_records=len(cases()) * len(runner.ARMS), engineering_sha256=hashes[0],
                                            score_sha256=hashes[1], verdict_sha256=hashes[2]))


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    command = parser.add_mutually_exclusive_group(required=True)
    command.add_argument('--seal', action='store_true')
    command.add_argument('--fixture', type=Path)
    command.add_argument('--output', type=Path)
    parser.add_argument('--workers', type=int, default=4)
    args = parser.parse_args()
    if args.seal:
        write_json(LOCK, manifest())
        print(lock())
    elif args.fixture:
        build(args.fixture, args.workers)
    else:
        hosted(args.output, args.workers)
