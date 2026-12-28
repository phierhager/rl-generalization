"""Freeze the live recurrence-based guard before selecting external task mechanisms."""

import argparse
from concurrent.futures import ProcessPoolExecutor
from hashlib import sha256
import json
from pathlib import Path

from confirmatory.study import file_hash, read_json, write_csv, write_json
from wide_transfer import live_local_scope_transfer_external as disclosed
from wide_transfer import live_replicated_scope_runner as study
from wide_transfer import verify_live_local_scope_transfer_freeze as previous
from wide_transfer.verify import ROOT


BASE = 'live-replicated-scope-transfer'
LOCK = ROOT / f'wide_transfer/{BASE}-learner-lock.json'
FIXTURES = tuple(ROOT / f'wide_transfer/{BASE}-{suffix}' for suffix in (
    'engineering.csv', 'engineering-cells.csv', 'engineering-verdict.json'))
DIAGNOSTIC = 'wide_transfer/local-scope-replicated-reading-support-verification.json'
SOURCES = (
    'WIDE_TRANSFER_LIVE_REPLICATED_SCOPE_TRANSFER_FREEZE.md',
    f'.github/workflows/wide-transfer-{BASE}-freeze.yml',
    'wide_transfer/live_replicated_scope_runner.py',
    'wide_transfer/local_scope_replicated_reading_support.py',
    'wide_transfer/local-scope-replicated-reading-support-lock.json',
    'wide_transfer/verify_live_replicated_scope_freeze.py', DIAGNOSTIC,
    'wide_transfer/live-local-scope-transfer-external-verification.json',
    *previous.SOURCES,
    *(path.relative_to(ROOT).as_posix() for path in FIXTURES),
)


def identities():
    return [(job['task'], job['law'], study.ENGINEERING) for job in disclosed.matrix(1)]


def manifest():
    source = read_json(ROOT / DIAGNOSTIC)
    diagnostic_seal = file_hash(ROOT / 'wide_transfer/local-scope-replicated-reading-support-lock.json')
    live = read_json(ROOT / 'wide_transfer/live-local-scope-transfer-external-verification.json')
    if (source['registration'] != diagnostic_seal or source['draws'] != 768 or source['byte_exact'] != 51
            or live['registration'] != disclosed.lock() or live['matched_draws'] != 30720
            or live['histories'] != live['byte_exact']):
        raise ValueError('require both authenticated studies supporting the transfer experiment')
    return dict(learner=diagnostic_seal, diagnostic_report=source['report_sha256'], prior_live=live['report_sha256'],
                arms=list(study.ARMS), namespace=study.NAMESPACE, engineering=study.ENGINEERING,
                first_draw=study.DRAWS[0], last_draw=study.DRAWS[-1], shards=study.SHARDS,
                sources={name: file_hash(ROOT / name) for name in SOURCES})


def lock():
    if read_json(LOCK) != manifest():
        raise ValueError('the frozen live learner, evidence accountant or scorer changed')
    return file_hash(LOCK)


def measure(identity):
    row = study.evaluate_case(disclosed.__name__, identity)
    histories = []
    for arm, trace in row['arms'].items():
        payload = json.dumps(trace, sort_keys=True, separators=(',', ':'), allow_nan=False).encode()
        histories.append(dict(family=row['family'], law=row['law'], draw=row['draw'], arm=arm,
                              trace_sha256=sha256(payload).hexdigest(), spent=trace['spent']))
    return histories, [study.cell(disclosed, (row,), arm) for arm in study.ARMS]


def build(output, workers):
    output.mkdir(parents=True, exist_ok=True)
    histories, cells = [], []
    with ProcessPoolExecutor(max_workers=workers) as pool:
        for exact, scored in pool.map(measure, identities()):
            histories.extend(exact)
            cells.extend(scored)
    if not any(cell['expanded_histories'] for cell in cells):
        raise ValueError('the hosted fixture must exercise the recurrence-based live fitting path')
    outputs = [output / fixture.name for fixture in FIXTURES]
    write_csv(outputs[0], histories)
    write_csv(outputs[1], cells)
    write_json(outputs[2], study.verdict(disclosed, cells))
    return outputs


def hosted(output, workers):
    expected = lock()
    digests = [file_hash(path) for path in build(output, workers)]
    if digests != [file_hash(path) for path in FIXTURES]:
        raise ValueError('the hosted engineering histories or scorer differ from the frozen fixtures')
    write_json(output / 'learner.json', dict(registration=expected, arms=list(study.ARMS), histories=len(identities()),
                                             arm_records=len(identities()) * len(study.ARMS),
                                             fixtures=dict(zip((file.name for file in FIXTURES), digests, strict=True))))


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
