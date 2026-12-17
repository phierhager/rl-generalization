"""Resume the independent audit of the signed checked-representation artifacts."""

import argparse
from collections import Counter
from concurrent.futures import ProcessPoolExecutor
import gzip
from hashlib import sha256
import json
from pathlib import Path
from unittest.mock import patch

from confirmatory.study import read_json, write_csv, write_json
from wide_transfer import live_checked_representation_external as design
from wide_transfer import verify_live_event_order_external_report as audit


def replay(line):
    with patch.object(audit, 'design', design):
        record, = audit.replay((('checkpoint',), line))
    if not record['byte_exact'] or record['signed_sha256'] != record['replay_sha256']:
        raise ValueError(f"independent replay differs for {record['family']}, {record['law']}, {record['draw']}")
    del record['cohort']
    return record


def replay_plan(source, receipts, base):
    plan = {line: set(labels) for labels, line in base}
    files = [source / f"{row['task']}-{row['law']}-{row['shard']}.jsonl.gz" for row in receipts]
    for file in sorted(files):
        with gzip.open(file, 'rb') as stream:
            for line in stream:
                row = json.loads(line)
                arms = row['arms'].values()
                if row['draw'] == design.study.DRAWS[-1]:
                    plan.setdefault(line, set()).add('final_identity')
                if any(score['raw_loss'] for arm in arms for score in arm.get('scores', {}).values()):
                    plan.setdefault(line, set()).add('assessment_loss')
                for field in ('paid_loss', 'scope_failure'):
                    if any(arm.get(field) for arm in arms):
                        plan.setdefault(line, set()).add(field)
    return plan


def verify(sources, official, output, workers):
    lock, source = design.lock(), output / 'source'
    with patch.object(audit.shared, 'design', design):
        receipts, base, _ = audit.shared.recover(sources, source, lock, partial=official is None)
    plan = replay_plan(source, receipts, base)
    if official is not None:
        members = audit.shared.authentication.authenticated_members(official, audit.shared.authentication.REPORT)
        with design.registration():
            design.study.harness.assemble(source, output / 'report')
        if any(payload != (output / 'report' / name).read_bytes() for name, payload in members.items()):
            raise ValueError('authenticated shards assembled a different report')

    checkpoint = output / 'replay-checkpoint.jsonl'
    cached = {}
    if checkpoint.exists():
        for line in checkpoint.read_text().splitlines():
            record = json.loads(line)
            digest = record['signed_sha256']
            if record['byte_exact'] and digest == record['replay_sha256']:
                cached[digest] = record
    planned = {sha256(line).hexdigest(): line for line in plan}
    for digest, line in planned.items():
        if digest in cached:
            signed = json.loads(line)
            if any(signed[key] != cached[digest][key] for key in ('family', 'law', 'draw')):
                raise ValueError('a checkpoint record does not match the authenticated identity')
    unmatched = [line for digest, line in planned.items() if digest not in cached]
    with checkpoint.open('a', encoding='utf-8') as stream, ProcessPoolExecutor(max_workers=workers) as pool:
        for record in pool.map(replay, unmatched):
            cached[record['signed_sha256']] = record
            stream.write(json.dumps(record, sort_keys=True)+'\n')
            stream.flush()

    matched = [dict(cached[sha256(line).hexdigest()], cohort=tag) for line in plan for tag in sorted(plan[line])]
    draws = sum(row['draws'] for row in receipts)
    exact = len({row['signed_sha256'] for row in matched})
    if exact != len(plan):
        raise ValueError('the authenticated independent replay plan must be complete')
    if official is not None:
        receipt = dict(registration=lock, report=official['id'], report_sha256=official['sha256'],
                       shards=len(receipts), matched_draws=draws, histories=len(plan), byte_exact=exact,
                       replays=dict(Counter(row['cohort'] for row in matched)))
        write_csv(output / 'signed-sources.csv', receipts)
        write_csv(output / 'independent-replays.csv', matched)
        write_json(output / 'verification.json', receipt)
    print(f'{len(receipts)} authenticated scientific shards, {draws} matched histories, {exact} exact independent replays.')


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--sources', type=Path, required=True)
    parser.add_argument('--report', type=Path)
    parser.add_argument('--output', type=Path, required=True)
    parser.add_argument('--workers', type=int, default=4)
    args = parser.parse_args()
    verify(read_json(args.sources), read_json(args.report) if args.report else None, args.output, args.workers)
