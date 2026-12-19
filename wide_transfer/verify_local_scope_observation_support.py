"""Authenticate the hosted observation support report and replay shard boundaries."""

import argparse
from hashlib import sha256
from itertools import product
import json
from pathlib import Path

from confirmatory.study import file_hash, read_json, write_csv, write_json
from wide_transfer import local_scope_observation_support as study
from wide_transfer.verify_delayed_joint_reply_report import authenticated_members


ENGINEERING = f'{study.BASE}-engineering'
REPORT = f'{study.BASE}-report'
REPORT_FILES = 'cells.csv', 'verdict.json', 'source-receipts.json'


def named_sources():
    return {f'{study.BASE}-source-{family}-{law}-{shard}': (family, law, shard)
            for (family, law), shard in product(study.CASES, range(study.SHARDS))}


def row_hash(row):
    canonical = json.dumps(row, sort_keys=True, allow_nan=False) + '\n'
    return sha256(canonical.encode()).hexdigest()


def verify(metadata, output, workers):
    shards = named_sources()
    if set(metadata) != set(shards) | {ENGINEERING, REPORT}:
        raise ValueError('require each registered source archive, engineering and the hosted report exactly once')
    source = output / 'source'
    source.mkdir(parents=True, exist_ok=True)
    reserved = authenticated_members(metadata[ENGINEERING], ('engineering.json',))['engineering.json']
    if sha256(reserved).hexdigest() != read_json(study.LOCK)['engineering']:
        raise ValueError('hosted engineering must reproduce the registered fixture')
    rows = json.loads(reserved)
    if [(row['family'], row['law'], row['draw']) for row in rows] != [(*case, study.RESERVED) for case in study.CASES]:
        raise ValueError('the engineering artifact must contain only the reserved identities')
    boundaries = [('engineering', row) for row in rows]
    signed, assembled = [], []
    for artifact, (family, law, shard) in sorted(shards.items()):
        name = study.source_name(family, law, shard)
        entry = metadata[artifact]
        payload = authenticated_members(entry, (name,))[name]
        path = source / name
        path.write_bytes(payload)
        samples = study.receipt(path)
        signed.append(dict(family=family, law=law, shard=shard, draws=len(samples), artifact=entry['id'],
                           archive_sha256=entry['sha256'], bytes=entry['bytes'], source_sha256=file_hash(path)))
        assembled.extend(samples)
        boundaries.extend((('first', samples[0]), ('last', samples[-1])))

    reproduced = study.evaluate([(row['family'], row['law'], row['draw']) for _, row in boundaries], workers)
    replays = []
    for (boundary, expected), observed in zip(boundaries, reproduced, strict=True):
        signed_digest, replay_digest = row_hash(expected), row_hash(observed)
        replays.append(dict(family=expected['family'], law=expected['law'], draw=expected['draw'], boundary=boundary,
                            signed_sha256=signed_digest, replay_sha256=replay_digest, byte_exact=signed_digest == replay_digest))
    write_csv(output / 'independent-replays.csv', replays)
    if not all(row['byte_exact'] for row in replays):
        raise ValueError('a shard boundary or engineering history cannot be reproduced exactly')

    hosted = authenticated_members(metadata[REPORT], REPORT_FILES)
    report = output / 'report'
    report.mkdir(exist_ok=True)
    cells = study.summarize(study.ordered(assembled))
    write_csv(report / 'cells.csv', cells)
    write_json(report / 'verdict.json', study.verdict(cells))
    write_json(report / 'source-receipts.json', {path.name: file_hash(path) for path in sorted(source.glob('*.json'))})
    if any((report / name).read_bytes() != hosted[name] for name in REPORT_FILES):
        raise ValueError('the authenticated sources must independently reproduce every hosted report file')
    write_csv(output / 'signed-sources.csv', signed)
    result = dict(registration=study.seal(), sources=len(shards), draws=len(assembled), byte_exact=len(replays),
                  engineering=metadata[ENGINEERING]['id'], engineering_sha256=metadata[ENGINEERING]['sha256'],
                  report=metadata[REPORT]['id'], report_sha256=metadata[REPORT]['sha256'])
    write_json(output / 'verification.json', result)
    return result


if __name__ == '__main__':
    args = argparse.ArgumentParser(description=__doc__)
    args.add_argument('--artifacts', type=Path, required=True)
    args.add_argument('--output', type=Path, required=True)
    args.add_argument('--workers', type=int, default=4)
    values = args.parse_args()
    print(json.dumps(verify(read_json(values.artifacts), values.output, values.workers), sort_keys=True))
