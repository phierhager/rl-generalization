"""Authenticate the preselection seal for randomized-prefix transfer."""

import argparse
from concurrent.futures import ProcessPoolExecutor
from hashlib import sha256
from itertools import product
import json
from pathlib import Path

from confirmatory.study import file_hash, read_json, write_json
from wide_transfer import pair_credit_transfer_external as previous
from wide_transfer import randomized_prefix_comparison as development
from wide_transfer.verify import ROOT


BASE = 'prefix-comparison-transfer'
LOCK = ROOT / f'wide_transfer/{BASE}-learner-lock.json'
PILOT = 'wide_transfer/randomized-prefix-development.csv'
PILOT_SHA = 'e46b0585ea5649bd10569f0fbe3d7718e9271590731cc41c13a2900df1565aee'
PRIOR = 'wide_transfer/pair-credit-transfer-external-verification.json'
SOURCES = ('WIDE_TRANSFER_RANDOMIZED_PREFIX_TRANSFER_FREEZE.md', f'.github/workflows/wide-transfer-{BASE}-freeze.yml',
           'wide_transfer/verify_prefix_transfer.py', 'wide_transfer/prefix_transfer_runner.py',
           'wide_transfer/randomized_prefix_comparison.py', 'wide_transfer/pair_rank_renewal_development.py',
           'wide_transfer/pair_model_selection_development.py', PILOT, PRIOR)
CASES = tuple(product((development.selection.GRAPH, development.selection.SPECTROMETRY),
                      ('stationary', 'dynamics', 'objective'), (2287598, 2287599)))


def predecessor():
    receipt = read_json(ROOT / PRIOR)
    digest = file_hash(ROOT / PILOT)
    if (receipt['registration'] != previous.lock() or receipt['report'] != 16966331658
            or receipt['histories'] != receipt['byte_exact'] or receipt['matched_draws'] != 30720 or digest != PILOT_SHA):
        raise ValueError('require the verified preceding external comparison and the exact disclosed pilot')
    return dict(registration=receipt['registration'], report=receipt['report'],
                report_sha256=receipt['report_sha256'], pilot=digest)


def manifest():
    return dict(preceding=predecessor(), sources={name: file_hash(ROOT / name) for name in SOURCES})


def verify():
    if manifest() != read_json(LOCK):
        raise ValueError('the candidate comparison or evaluation changed after its seal')
    return file_hash(LOCK)


def reproduce(identity):
    rows = development.evaluate(identity)
    data = (json.dumps(rows, sort_keys=True, separators=(',', ':'), allow_nan=False) + '\n').encode()
    if {row['comparisons'] for row in rows} != set(development.BUDGETS):
        raise ValueError('readiness must exercise the complete comparison allowance')
    family, law, draw = identity
    return dict(family=family, law=law, draw=draw, fitted=rows[0]['fitted'], sha256=sha256(data).hexdigest())


def authenticate_rows(rows):
    fitted = {row['family'] for row in rows if row['fitted']}
    if (len(rows) != len(CASES) or {(row['family'], row['law'], row['draw']) for row in rows} != set(CASES)
            or fitted != {family for family, _, _ in CASES} or all(row['fitted'] for row in rows)):
        raise ValueError('readiness must reproduce successful fits in both families and an unidentified pair')


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    operation = parser.add_mutually_exclusive_group(required=True)
    operation.add_argument('--seal', action='store_true')
    operation.add_argument('--output', type=Path)
    parser.add_argument('--workers', type=int, default=2)
    args = parser.parse_args()
    if args.seal:
        write_json(LOCK, manifest())
    else:
        learner = verify()
        with ProcessPoolExecutor(max_workers=args.workers) as pool:
            rows = list(pool.map(reproduce, CASES))
        authenticate_rows(rows)
        args.output.parent.mkdir(parents=True, exist_ok=True)
        write_json(args.output, dict(learner=learner, preceding=predecessor(), replays=rows))
