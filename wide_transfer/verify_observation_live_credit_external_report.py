"""Authenticate report and replay the boundaries and incidents of the live reward-credit comparison."""

import argparse
import gzip
import json
from collections import Counter
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
from unittest.mock import patch

from confirmatory.study import read_json, write_csv, write_json
from wide_transfer import observation_live_credit_transfer_external as design
from wide_transfer import verify_public_history_reuse_external_report as shared


def replay(item):
    with patch.object(shared, 'design', design):
        return shared.replay(item)


def verify(sources, official, output, workers):
    source = output / 'source'
    lock = design.lock()
    with patch.object(shared, 'design', design):
        receipts, initial, _ = shared.recover(sources, source, lock, partial=False)
    plan = {line: set(labels) for labels, line in initial}
    for file in sorted(source.glob('*.jsonl.gz')):
        for line in gzip.decompress(file.read_bytes()).splitlines(keepends=True):
            row = json.loads(line)
            if any(score['raw_loss'] for arm in row['arms'].values() for score in arm.get('scores', {}).values()):
                plan.setdefault(line, set()).add('assessment_loss')
    authenticated = shared.authentication.authenticated_members(official, shared.authentication.REPORT)
    with design.registration():
        design.study.harness.assemble(source, output / 'report')
    if any(payload != (output / 'report' / name).read_bytes() for name, payload in authenticated.items()):
        raise ValueError('authenticated source shards assembled a different scientific report')
    write_csv(output / 'signed-sources.csv', receipts)
    print(f'Authenticated {len(receipts)} shards. Replaying {len(plan)} histories.', flush=True)
    items = [(tuple(sorted(labels)), line) for line, labels in plan.items()]
    with ProcessPoolExecutor(max_workers=workers) as pool:
        replays = [row for records in pool.map(replay, items) for row in records]
    write_csv(output / 'independent-replays.csv', replays)
    result = dict(registration=lock, report=official['id'], report_sha256=official['sha256'],
                  shards=len(receipts), matched_draws=sum(row['draws'] for row in receipts), histories=len(plan),
                  byte_exact=len({row['signed_sha256'] for row in replays if row['byte_exact']}),
                  replays=dict(Counter(row['cohort'] for row in replays)))
    write_json(output / 'verification.json', result)
    if result['byte_exact'] != result['histories']:
        raise ValueError('at least one signed live history failed independent reproduction')


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--sources', type=Path, required=True)
    parser.add_argument('--report', type=Path, required=True)
    parser.add_argument('--output', type=Path, required=True)
    parser.add_argument('--workers', type=int, default=4)
    args = parser.parse_args()
    verify(read_json(args.sources), read_json(args.report), args.output, args.workers)
