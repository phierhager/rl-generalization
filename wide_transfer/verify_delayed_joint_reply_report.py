"""Independently verify hosted external portfolio shards, report and operating losses."""

import argparse
import gzip
import json
from concurrent.futures import ProcessPoolExecutor
from hashlib import sha256
from io import BytesIO
from pathlib import Path
from unittest.mock import patch
from zipfile import ZipFile

from confirmatory.study import read_json, write_csv, write_json
from wide_transfer import clock_context_motion_stage_diagnostics as stages
from wide_transfer import delayed_joint_reply_external as design
from wide_transfer.verify_randomized_motion_transfer_replays import compare


PREFIX = design.BASE
study = design.study
REPORT = ('cells.csv', 'source-receipts.csv', 'verdict.json')


def authenticated_members(metadata, members):
    path = Path(metadata['path'])
    payload = path.read_bytes()
    if len(payload) != metadata['bytes'] or sha256(payload).hexdigest() != metadata['sha256']:
        raise ValueError(f"artifact {metadata['id']} differs from its authenticated ZIP digest")
    with ZipFile(BytesIO(payload)) as archive:
        if sorted(archive.namelist()) != sorted(members):
            raise ValueError(f"artifact {metadata['id']} has an unexpected file roster")
        return {name: archive.read(name) for name in members}


def names(family, law, shard):
    prefix = f'{family}-{law}-{shard}.jsonl'
    return f'{prefix}.gz', f'{prefix}.json'


def signed_rows(archive, family, law, shard, lock, *, engineering=False):
    payload, receipt = names(family, law, shard)
    expected = design.roster(family, law, shard, engineering=engineering)
    registration = dict(lock=lock, sha256=sha256(archive[payload]).hexdigest(), draws=len(expected))
    if json.loads(archive[receipt]) != registration:
        raise ValueError(f'invalid source receipt in {payload}')
    lines = gzip.decompress(archive[payload]).splitlines(keepends=True)
    for identity, line in zip(expected, lines, strict=True):
        row = json.loads(line)
        if ((row['family'], row['law'], row['draw']) != identity
                or row['task'] != identity[0] or set(row['arms']) != set(study.ARMS)):
            raise ValueError(f'unauthenticated identity or an unpaired comparison in {payload}')
    return registration, lines


def recover_sources(metadata, output, lock, *, partial=False):
    output.mkdir(parents=True, exist_ok=True)
    expected = design.matrix()
    names_by_artifact = {f"{PREFIX}-source-{row['task']}-{row['law']}-{row['shard']}": row for row in expected}
    engineering_name = f'{PREFIX}-engineering'
    receipts, replays = [], []
    if not partial and set(metadata) != set(names_by_artifact) | {engineering_name}:
        raise ValueError('a complete report requires every authenticated science and engineering archive')
    if engineering_name in metadata:
        engineering = design.matrix(1)
        expected_members = [file for job in engineering for file in names(job['task'], job['law'], 0)]
        archive = authenticated_members(metadata[engineering_name], expected_members)
        for job in engineering:
            _, lines = signed_rows(archive, job['task'], job['law'], 0, lock, engineering=True)
            replays.append((('engineering',), lines[0]))
    for name, entry in sorted(metadata.items()):
        if name == engineering_name:
            continue
        job = names_by_artifact[name]
        family, law, shard = job['task'], job['law'], job['shard']
        archive = authenticated_members(entry, names(family, law, shard))
        receipt, lines = signed_rows(archive, family, law, shard, lock)
        for file, payload in archive.items():
            (output / file).write_bytes(payload)
        receipts.append(dict(job, artifact=entry['id'], archive_sha256=entry['sha256'], bytes=entry['bytes'], **receipt))
        for index, line in enumerate(lines):
            row = json.loads(line)
            labels = []
            if index == 0 and shard in (0, study.SHARDS - 1):
                labels.append('science')
            if any(record.get('any_raw_loss') for record in row['arms'].values()):
                labels.append('operating_loss')
            if any(record.get('paid_loss') or record.get('scope_failure') for record in row['arms'].values()):
                labels.append('scope')
            if labels:
                replays.append((tuple(labels), line))
    return receipts, replays


def replay(item):
    labels, line = item
    expected = json.loads(line)
    identity = expected['family'], expected['law'], expected['draw']
    observed = study.evaluate_case(design.__name__, identity)
    encoded = (json.dumps(observed, sort_keys=True, separators=(',', ':'), allow_nan=False) + '\n').encode()
    diagnostics = compare(json.loads(encoded), expected)
    record = dict(family=identity[0], law=identity[1], draw=identity[2], signed_sha256=sha256(line).hexdigest(),
                  replay_sha256=sha256(encoded).hexdigest(), byte_exact=encoded == line,
                  numeric_diagnostics=len(diagnostics),
                  max_diagnostic_delta=max((amount for _, amount in diagnostics), default=0.))
    return [dict(record, cohort=label) for label in labels]


def main():
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument('--sources', required=True, type=Path)
    cli.add_argument('--report', type=Path)
    cli.add_argument('--output', required=True, type=Path)
    cli.add_argument('--workers', type=int, default=6)
    args = cli.parse_args()
    signature = design.lock()
    output, source = args.output, args.output / 'sources'
    receipts, jobs = recover_sources(read_json(args.sources), source, signature, partial=args.report is None)
    print(f'{len(receipts)} scientific shards matched their source and ZIP digests.', flush=True)
    if args.report is None:
        return

    report = read_json(args.report)
    official = authenticated_members(report, REPORT)
    with (patch.object(design, 'lock', lambda: signature), study.registration(design)):
        study.harness.assemble(source, output / 'report')
    if any((output / 'report' / name).read_bytes() != data for name, data in official.items()):
        raise ValueError('the hosted report disagrees with independent assembly')
    write_csv(output / 'signed-sources.csv', receipts)
    attribution = stages.observations(source, protected=set(design.NOMINATIONS), arms=study.ARMS, draws=study.DRAWS)
    write_csv(output / 'stages.csv', list(attribution))
    print(f'Report matched. Replaying {len(jobs)} selected and safety-relevant histories.', flush=True)
    with ProcessPoolExecutor(max_workers=args.workers) as pool:
        confirmed = [row for outcome in pool.map(replay, jobs) for row in outcome]
    write_csv(output / 'independent-replays.csv', confirmed)
    verification = dict(registration=signature, report=report['id'], report_sha256=report['sha256'],
                        source_count=len(receipts), matched_draws=sum(row['draws'] for row in receipts),
                        independent_histories=len(jobs),
                        replays={label: sum(row['cohort'] == label for row in confirmed)
                                 for label in ('engineering', 'science', 'operating_loss', 'scope')})
    write_json(output / 'verification.json', verification)
    print(verification)


if __name__ == '__main__':
    main()
