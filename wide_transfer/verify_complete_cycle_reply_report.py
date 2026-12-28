"""Authenticate the complete-cycle comparison and independently replay key histories."""

import argparse
import gzip
import json
from concurrent.futures import ProcessPoolExecutor
from hashlib import sha256
from pathlib import Path

from confirmatory.study import read_json, write_csv, write_json
from wide_transfer import complete_cycle_reply_study as study
from wide_transfer import verify_delayed_joint_reply_report as authentication


PREFIX = 'complete-cycle-reply'


def shard(archive, task, law, index, lock, *, engineering=False):
    payload, receipt = authentication.names(task, law, index)
    planned = study.roster(task, law, index, engineering=engineering)
    expected = dict(lock=lock, sha256=sha256(archive[payload]).hexdigest(), draws=len(planned))
    if json.loads(archive[receipt]) != expected:
        raise ValueError(f'bad independent receipt for {payload}')
    rows = gzip.decompress(archive[payload]).splitlines(keepends=True)
    for line, identity in zip(rows, planned, strict=True):
        value = json.loads(line)
        if ((value['task'], value['law'], value['draw']) != identity or value['family'] != task
                or set(value['arms']) != set(study.ARMS)):
            raise ValueError(f'{payload} changed the paired assessment roster')
    return expected, rows


def verify_sources(metadata, output, lock):
    output.mkdir(parents=True, exist_ok=True)
    plans = study.matrix()
    groups = {f"{PREFIX}-source-{job['task']}-{job['law']}-{job['shard']}": job for job in plans}
    engineering = f'{PREFIX}-engineering'
    if metadata.keys() != (groups.keys() | {engineering}):
        raise ValueError('provide every source ZIP plus the separate hosted engineering preview')
    sources, replays = [], []
    preview = study.matrix(1)
    filenames = [name for job in preview for name in authentication.names(job['task'], job['law'], 0)]
    archive = authentication.authenticated_members(metadata[engineering], filenames)
    for job in preview:
        _, rows = shard(archive, job['task'], job['law'], 0, lock, engineering=True)
        replays.append((('engineering',), rows[0]))
    for key, job in sorted(groups.items()):
        entry = metadata[key]
        task, law, index = job['task'], job['law'], job['shard']
        archive = authentication.authenticated_members(entry, authentication.names(task, law, index))
        receipt, lines = shard(archive, task, law, index, lock)
        sources.append(dict(job, artifact=entry['id'], archive_sha256=entry['sha256'], bytes=entry['bytes'], **receipt))
        for file, payload in archive.items():
            (output / file).write_bytes(payload)
        for position, line in enumerate(lines):
            arms = json.loads(line)['arms'].values()
            labels = []
            if position == 0 and index in (0, study.SHARDS - 1):
                labels.append('science')
            if any(arm['any_raw_loss'] or arm['paid_loss'] or arm['scope_failure'] for arm in arms):
                labels.append('operating_or_scope_loss')
            if labels:
                replays.append((tuple(labels), line))
    return sources, replays


def replay(item):
    labels, line = item
    expected = json.loads(line)
    identity = expected['task'], expected['law'], expected['draw']
    actual = study.case(identity)
    observed = (json.dumps(actual, sort_keys=True, separators=(',', ':'), allow_nan=False) + '\n').encode()
    deltas = authentication.compare(json.loads(observed), expected)
    receipt = dict(task=identity[0], law=identity[1], draw=identity[2], signed_sha256=sha256(line).hexdigest(),
                   replay_sha256=sha256(observed).hexdigest(), byte_exact=line == observed, deltas=len(deltas),
                   largest_delta=max((value for _, value in deltas), default=0.))
    return [dict(receipt, cohort=label) for label in labels]


def main():
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument('--sources', type=Path, required=True)
    cli.add_argument('--report', type=Path, required=True)
    cli.add_argument('--output', type=Path, required=True)
    options = cli.parse_args()
    output = options.output
    hosted = read_json(options.report)
    report = authentication.authenticated_members(hosted, authentication.REPORT)
    with study.registration():
        lock = study.harness.seal()
        receipts, jobs = verify_sources(read_json(options.sources), output / 'source', lock)
        study.harness.assemble(output / 'source', output / 'report')
    if any(data != (output / 'report' / file).read_bytes() for file, data in report.items()):
        raise ValueError('hosted report and independent report assembly differ')
    write_csv(output / 'signed-sources.csv', receipts)
    print(f'{len(receipts)} sources authenticated. Replaying {len(jobs)} histories.', flush=True)
    with ProcessPoolExecutor(max_workers=4) as workers:
        checks = [row for group in workers.map(replay, jobs) for row in group]
    write_csv(output / 'independent-replays.csv', checks)
    exact = {row['signed_sha256'] for row in checks if row['byte_exact']}
    outcome = dict(registration=lock, report=hosted['id'], report_sha256=hosted['sha256'],
                   shards=len(receipts), matched_draws=sum(row['draws'] for row in receipts),
                   histories=len(jobs), byte_exact=len(exact))
    write_json(output / 'verification.json', outcome)
    print(outcome)


if __name__ == '__main__':
    main()
