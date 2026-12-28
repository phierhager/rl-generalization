"""Authenticate both adaptive evidence paths before choosing new families."""

import argparse
from concurrent.futures import ProcessPoolExecutor
from csv import DictReader
from hashlib import sha256
import json
from pathlib import Path

from confirmatory.study import file_hash, read_json, write_json
from wide_transfer import adaptive_terminal_evidence_study as disclosed
from wide_transfer.verify import ROOT


BASE = 'adaptive-evidence-transfer'
LOCK = ROOT / f'wide_transfer/{BASE}-learner-lock.json'
RESULT = 'wide_transfer/adaptive-terminal-evidence'
SOURCES = ('WIDE_TRANSFER_ADAPTIVE_EVIDENCE_TRANSFER_FREEZE.md',
           'WIDE_TRANSFER_ADAPTIVE_TERMINAL_EVIDENCE_RESULTS.md',
           f'.github/workflows/wide-transfer-{BASE}-freeze.yml',
           'wide_transfer/adaptive_evidence_transfer_runner.py', 'wide_transfer/verify_adaptive_evidence_transfer.py',
           f'{RESULT}-verification.json', f'{RESULT}-independent-replays.csv',
           f'{RESULT}-cells.csv', f'{RESULT}-verdict.json')
CASES = tuple((family, law, disclosed.ENGINEERING) for family in disclosed.FAMILIES for law in disclosed.regimes(family))


def predecessor():
    registration = disclosed.lock()
    receipt = read_json(ROOT / f'{RESULT}-verification.json')
    verdict = read_json(ROOT / f'{RESULT}-verdict.json')
    if (receipt['registration'] != registration or receipt['report'] != 16959110010 or receipt['shards'] != 92
            or receipt['matched_draws'] != 11776 or receipt['histories'] != receipt['byte_exact']
            or receipt['replays'].get('engineering') != len(CASES)
            or not verdict['gates']['adaptive_lift'] or not verdict['gates']['direct_comparison']):
        raise ValueError('authenticate the disclosed comparison and its paired evidence before selecting new families')
    return dict(registration=registration, report=receipt['report'], report_sha256=receipt['report_sha256'])


def manifest():
    return dict(preceding=predecessor(), sources={name: file_hash(ROOT / name) for name in SOURCES})


def verify():
    if read_json(LOCK) != manifest():
        raise ValueError('the preselection learner or its transfer evaluation changed')
    return file_hash(LOCK)


def reproduce(identity):
    row = disclosed.compare(identity)
    data = (json.dumps(row, sort_keys=True, separators=(',', ':'), allow_nan=False) + '\n').encode()
    if identity[0] == disclosed.REFUSAL:
        if any(trace != dict(refused=True, spent=0) for trace in row['arms'].values()):
            raise ValueError('reproduce both inadequate-scope refusals')
        path = dict(refused=True)
    else:
        if any(trace['paid_loss'] or trace['scope_failure'] for trace in row['arms'].values()):
            raise ValueError('reproduce protected engineering scope')
        approvals = {arm: sum(record['stage'] == 'extension_screen_passed' for record in trace['history_return'])
                     for arm, trace in row['arms'].items()}
        path = dict(extended_screen_passes=approvals)
    family, law, draw = identity
    return dict(family=family, law=law, draw=draw, sha256=sha256(data).hexdigest(), **path)


def authenticated_engineering(rows):
    with (ROOT / f'{RESULT}-independent-replays.csv').open(encoding='utf-8', newline='') as source:
        records = [row for row in DictReader(source) if row['cohort'] == 'engineering']
    expected = {(row['family'], row['law'], int(row['draw'])): row['signed_sha256'] for row in records
                if row['byte_exact'] == 'True' and row['signed_sha256'] == row['replay_sha256']}
    actual = {(row['family'], row['law'], row['draw']): row['sha256'] for row in rows}
    if len(expected) != len(records) or len(actual) != len(rows) or set(actual) != set(CASES) or expected != actual:
        raise ValueError('reproduce every previously authenticated engineering history byte for byte')
    for arm in (disclosed.MORE, disclosed.DIRECT):
        if not any(row.get('extended_screen_passes', {}).get(arm) for row in rows):
            raise ValueError('the readiness replay must exercise both evidence branches')


if __name__ == '__main__':
    cli = argparse.ArgumentParser(description=__doc__)
    operation = cli.add_mutually_exclusive_group(required=True)
    operation.add_argument('--seal', action='store_true')
    operation.add_argument('--output', type=Path)
    cli.add_argument('--workers', type=int, default=2)
    args = cli.parse_args()
    if args.seal:
        write_json(LOCK, manifest())
    else:
        learner = verify()
        with ProcessPoolExecutor(max_workers=args.workers) as pool:
            rows = list(pool.map(reproduce, CASES))
        authenticated_engineering(rows)
        args.output.parent.mkdir(parents=True, exist_ok=True)
        write_json(args.output, dict(learner=learner, preceding=predecessor(), replays=rows))
