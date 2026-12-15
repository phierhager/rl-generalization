"""Authenticate hosted public-history assessment, attribute routes and replay exposure."""

import argparse
from collections import Counter, defaultdict
from concurrent.futures import ProcessPoolExecutor
import gzip
from hashlib import sha256
import json
from pathlib import Path

from confirmatory.study import read_json, write_csv, write_json
from wide_transfer import clock_context_motion_stage_diagnostics as stage
from wide_transfer import public_history_reuse_external as design
from wide_transfer import verify_delayed_joint_reply_report as authentication


def source_lines(archive, job, lock, *, engineering=False):
    task, law, shard = (job[name] for name in ('task', 'law', 'shard'))
    gz_name, proof_name = authentication.names(task, law, shard)
    expected = design.roster(task, law, shard, engineering=engineering)
    receipt = dict(lock=lock, sha256=sha256(archive[gz_name]).hexdigest(), draws=len(expected))
    if json.loads(archive[proof_name]) != receipt:
        raise ValueError(f'invalid source receipt in {gz_name}')
    lines = gzip.decompress(archive[gz_name]).splitlines(keepends=True)
    for identity, entry in zip(expected, lines, strict=True):
        record = json.loads(entry)
        if ((record['family'], record['law'], record['draw']) != identity
                or record['task'] != task or set(record['arms']) != set(design.study.ARMS)):
            raise ValueError(f'source does not preserve its registered roster in {gz_name}')
    return receipt, lines


def recover(metadata, output, lock, *, partial):
    output.mkdir(parents=True, exist_ok=True)
    choices = design.matrix()
    jobs = {f"{design.BASE}-source-{entry['task']}-{entry['law']}-{entry['shard']}": entry for entry in choices}
    preview = f'{design.BASE}-engineering'
    if not partial and set(metadata) != (set(jobs) | {preview}):
        raise ValueError('provide the authenticated engineering ZIP and every scientific archive')
    receipts, replay_plan = [], []
    statuses = defaultdict(Counter)
    if preview in metadata:
        engineering = design.matrix(1)
        files = [name for entry in engineering for name in authentication.names(entry['task'], entry['law'], 0)]
        archive = authentication.authenticated_members(metadata[preview], files)
        for job in engineering:
            _, lines = source_lines(archive, job, lock, engineering=True)
            replay_plan.append((('engineering',), lines[0]))
    for key, entry in sorted(metadata.items()):
        if key == preview:
            continue
        job = jobs[key]
        family, law, shard = job['task'], job['law'], job['shard']
        archive = authentication.authenticated_members(entry, authentication.names(family, law, shard))
        receipt, lines = source_lines(archive, job, lock)
        receipts.append(dict(job, artifact=entry['id'], archive_sha256=entry['sha256'], bytes=entry['bytes'], **receipt))
        for file, payload in archive.items():
            (output / file).write_bytes(payload)
        for index, line in enumerate(lines):
            row = json.loads(line)
            purposes = []
            if index == 0 and shard in (0, design.study.SHARDS - 1):
                purposes.append('science')
            if any(arm.get('any_raw_loss') for arm in row['arms'].values()):
                purposes.append('operating_loss')
            if any(arm.get('paid_loss') or arm.get('scope_failure') for arm in row['arms'].values()):
                purposes.append('scope')
            if purposes:
                replay_plan.append((tuple(purposes), line))
            for arm, outcome in row['arms'].items():
                group = statuses[family, law, arm]
                for fit in outcome.get('trials', ()):
                    group['fit_attempt'] += 1
                    for field in ('preview_replay', 'joint_reply', 'clock_motion_status'):
                        if fit.get(field):
                            group[field, fit[field]] += 1
    compiled = []
    for (family, law, arm), counts in sorted(statuses.items()):
        fields = {}
        for field in ('preview_replay', 'joint_reply', 'clock_motion_status'):
            fields[field] = json.dumps({key[1]: count for key, count in counts.items()
                                        if isinstance(key, tuple) and key[0] == field}, sort_keys=True)
        compiled.append(dict(family=family, law=law, arm=arm, fit_attempts=counts['fit_attempt'], **fields))
    return receipts, replay_plan, compiled


def replay(item):
    purposes, line = item
    expected = json.loads(line)
    identity = expected['family'], expected['law'], expected['draw']
    actual = design.study.evaluate_case(design.__name__, identity)
    payload = (json.dumps(actual, sort_keys=True, separators=(',', ':'), allow_nan=False) + '\n').encode()
    deltas = authentication.compare(json.loads(payload), expected)
    record = dict(family=identity[0], law=identity[1], draw=identity[2], byte_exact=payload == line,
                  signed_sha256=sha256(line).hexdigest(), replay_sha256=sha256(payload).hexdigest(),
                  diagnostic_deltas=len(deltas), largest_delta=max((value for _, value in deltas), default=0.))
    return [dict(record, cohort=purpose) for purpose in purposes]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--sources', type=Path, required=True)
    parser.add_argument('--report', type=Path)
    parser.add_argument('--output', type=Path, required=True)
    parser.add_argument('--workers', type=int, default=4)
    args = parser.parse_args()
    lock, output = design.lock(), args.output
    source = output / 'source'
    receipts, plan, statuses = recover(read_json(args.sources), source, lock, partial=args.report is None)
    print(f'Authenticated {len(receipts)} scientific archives.', flush=True)
    if args.report is None:
        return
    official = read_json(args.report)
    hosted = authentication.authenticated_members(official, authentication.REPORT)
    with design.study.registration(design):
        design.study.harness.assemble(source, output / 'report')
    if any(payload != (output / 'report' / name).read_bytes() for name, payload in hosted.items()):
        raise ValueError('the signed scientific archives assembled a different report')
    write_csv(output / 'signed-sources.csv', receipts)
    write_csv(output / 'discovery-status.csv', statuses)
    stages = stage.observations(source, protected=set(design.NOMINATIONS), arms=design.study.ARMS,
                                draws=design.study.DRAWS)
    write_csv(output / 'stages.csv', list(stages))
    print(f'Report reproduced from authenticated shards. Replaying {len(plan)} histories.', flush=True)
    with ProcessPoolExecutor(max_workers=args.workers) as pool:
        checked = [row for group in pool.map(replay, plan) for row in group]
    write_csv(output / 'independent-replays.csv', checked)
    stats = dict(registration=lock, report=official['id'], report_sha256=official['sha256'],
                 shards=len(receipts), matched_draws=sum(row['draws'] for row in receipts), histories=len(plan),
                 byte_exact=len({row['signed_sha256'] for row in checked if row['byte_exact']}),
                 replays=dict(Counter(row['cohort'] for row in checked)))
    write_json(output / 'verification.json', stats)
    print(stats)


if __name__ == '__main__':
    main()
