"""Resume missing original shards in smaller execution partitions."""

import argparse
from concurrent.futures import ProcessPoolExecutor
from functools import partial
from itertools import product
from pathlib import Path

from confirmatory.study import file_hash, read_json, write_json
from online_study.__main__ import compressed_records, read_records
from wide_transfer import recurrent_archive_transfer_panel as panel
from wide_transfer import recurrent_archive_transfer_study as study
from wide_transfer.protected_prefix_study import roster


PARTS = 4


def identities(family, shard, engineering):
    return tuple(roster(panel, family, shard, engineering=engineering))


def partition(family, shard, part):
    return f'{family}-{shard}-part-{part}.jsonl.gz'


def part_receipt(path, family, shard, part, engineering, size):
    return dict(sha256=file_hash(path), lock=panel.lock(), rows=size, family=family,
                shard=shard, part=part, parts=PARTS, engineering=engineering)


def metadata(family, shard, part, engineering, path):
    calls = identities(family, shard, engineering)[part::PARTS]
    if not calls:
        raise ValueError('the requested execution partition has no original identities')
    return part_receipt(path, family, shard, part, engineering, len(calls))


def generate(family, shard, part, output, engineering=False):
    if not 0 <= part < PARTS:
        raise ValueError('the execution partition is outside the frozen split')
    output.mkdir(parents=True, exist_ok=True)
    path = output/partition(family, shard, part)
    calls = identities(family, shard, engineering)[part::PARTS]
    if not calls:
        raise ValueError('the execution partition is empty')
    compute = partial(study.evaluate, registration=panel.__name__)
    with compressed_records(path) as emit, ProcessPoolExecutor(max_workers=2) as pool:
        for row in pool.map(compute, calls, chunksize=2):
            emit(row)
    write_json(path.with_suffix('.json'), metadata(family, shard, part, engineering, path))


def merge(family, shard, source, output, engineering=False):
    calls = identities(family, shard, engineering)
    names = {part: partition(family, shard, part) for part in range(PARTS) if calls[part::PARTS]}
    matches = list(source.rglob(f'{family}-{shard}-part-*.jsonl.gz'))
    paths = {path.name: path for path in matches}
    if set(paths) != set(names.values()) or len(matches) != len(paths):
        raise ValueError('every original execution partition must be present')
    rows = []
    for part, name in names.items():
        path = paths[name]
        if read_json(path.with_suffix('.json')) != metadata(family, shard, part, engineering, path):
            raise ValueError(f'partition receipt does not match the original study: {path.name}')
        rows.append(read_records(path))
    output.mkdir(parents=True, exist_ok=True)
    path = output/f'{family}-{shard}.jsonl.gz'
    with compressed_records(path) as emit:
        for index, identity in enumerate(calls):
            row = next(rows[index % PARTS])
            study.validate(panel.PANEL, row, identity)
            emit(row)
        if any(next(stream, None) is not None for stream in rows):
            raise ValueError('a partition contains additional identities')
    write_json(path.with_suffix('.json'), dict(sha256=file_hash(path), lock=panel.lock(), rows=len(calls)))


def matrix(source):
    jobs = read_json(source)
    if not isinstance(jobs, list) or any(set(job) != {'family','shard'} or type(job['shard']) is not int
                                         for job in jobs):
        raise ValueError('the recovery plan requires explicit original family and shard identifiers')
    verified = {(job['family'], job['shard']) for job in study.matrix(panel)['include']}
    chosen = {(job['family'], job['shard']) for job in jobs}
    if len(jobs) != len(chosen) or not chosen <= verified or not 1 <= len(chosen) <= 64:
        raise ValueError('select up to 64 distinct missing jobs from the original matrix')
    return dict(include=[dict(family=family, shard=shard, part=part)
                         for (family, shard), part in product(sorted(chosen), range(PARTS))])


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest='command', required=True)
    plan = commands.add_parser('matrix')
    plan.add_argument('--source', required=True, type=Path)
    for command in ('generate', 'merge'):
        runner = commands.add_parser(command)
        runner.add_argument('--family', choices=panel.SHARDS, required=True)
        runner.add_argument('--shard', required=True, type=int)
        runner.add_argument('--output', required=True, type=Path)
        runner.add_argument('--engineering', action='store_true')
        if command == 'generate':
            runner.add_argument('--part', required=True, type=int)
        else:
            runner.add_argument('--source', required=True, type=Path)
    args = parser.parse_args()
    if args.command == 'matrix':
        import json
        print(json.dumps(matrix(args.source)))
    elif args.command == 'generate':
        generate(args.family, args.shard, args.part, args.output, args.engineering)
    else:
        merge(args.family, args.shard, args.source, args.output, args.engineering)
