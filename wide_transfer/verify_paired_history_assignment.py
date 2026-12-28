"""Authenticate the paired-assignment diagnostic and independently replay signed rows."""

import argparse
from concurrent.futures import ProcessPoolExecutor
from hashlib import sha256
import json
from pathlib import Path
from unittest.mock import patch

from confirmatory.study import read_json, write_csv, write_json
from wide_transfer import paired_history_assignment_study as study
from wide_transfer import verify_public_history_reuse_external_report as shared


def replay(item):
    cohort, previous = item
    row = json.loads(previous)
    identity = row['family'], row['law'], row['draw']
    fresh = study.compare(identity)
    payload = (json.dumps(fresh, sort_keys=True, separators=(',', ':'), allow_nan=False) + '\n').encode()
    return dict(family=identity[0], law=identity[1], draw=identity[2], cohort=cohort,
                signed_sha256=sha256(previous).hexdigest(), replay_sha256=sha256(payload).hexdigest(),
                byte_exact=payload == previous)


def verify(sources, official, output, workers):
    auth = shared.authentication
    recognized = study.matrix()
    names = {f"{study.BASE}-source-{job['task']}-{job['law']}-{job['shard']}": job for job in recognized}
    engineering = f'{study.BASE}-engineering'
    if set(sources) != (set(names) | {engineering}):
        raise ValueError('need all signed diagnostic shards and the engineering archive')
    folder = output / 'source'
    folder.mkdir(parents=True, exist_ok=True)
    lock = study.lock()
    preview_jobs = study.matrix(1)
    preview_files = [name for job in preview_jobs for name in auth.names(job['task'], job['law'], 0)]
    preview = auth.authenticated_members(sources[engineering], preview_files)
    plan, receipts = [], []
    with patch.object(study, 'study', study, create=True), patch.object(shared, 'design', study):
        for job in preview_jobs:
            _, result = shared.source_lines(preview, job, lock, engineering=True)
            plan.append(('engineering', result[0]))
        for name, job in sorted(names.items()):
            entry = sources[name]
            data = auth.authenticated_members(entry, auth.names(job['task'], job['law'], job['shard']))
            proof, lines = shared.source_lines(data, job, lock)
            receipts.append(dict(job, artifact=entry['id'], archive_sha256=entry['sha256'], bytes=entry['bytes'], **proof))
            for file, contents in data.items():
                (folder / file).write_bytes(contents)
            for index, line in enumerate(lines):
                record = json.loads(line)
                failed = any(row['scope'] or row['gain'] is None for row in record['arms'].values())
                edge = index == 0 and job['shard'] in (0, study.SHARDS - 1)
                if failed or edge:
                    plan.append(('scope' if failed else 'science', line))
    with study.registration():
        study.harness.assemble(folder, output / 'report')
    hosted = auth.authenticated_members(official, auth.REPORT)
    if any(contents != (output / 'report' / name).read_bytes() for name, contents in hosted.items()):
        raise ValueError('the authenticated archives assembled a different diagnostic report')
    with ProcessPoolExecutor(max_workers=workers) as pool:
        checked = list(pool.map(replay, plan))
    write_csv(output / 'signed-sources.csv', receipts)
    write_csv(output / 'independent-replays.csv', checked)
    summary = dict(registration=lock, report=official['id'], report_sha256=official['sha256'],
                   shards=len(receipts), matched_draws=sum(row['draws'] for row in receipts), histories=len(checked),
                   byte_exact=sum(row['byte_exact'] for row in checked))
    write_json(output / 'verification.json', summary)
    print(summary)
    if summary['histories'] != summary['byte_exact']:
        raise ValueError('a signed diagnostic history failed independent replay')


if __name__ == '__main__':
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument('--sources', type=Path, required=True)
    cli.add_argument('--report', type=Path, required=True)
    cli.add_argument('--output', type=Path, required=True)
    cli.add_argument('--workers', type=int, default=3)
    args = cli.parse_args()
    verify(read_json(args.sources), read_json(args.report), args.output, args.workers)
