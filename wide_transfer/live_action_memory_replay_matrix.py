"""Reproduce already registered action-memory traces on independent workflow runners."""

import argparse
from pathlib import Path

from confirmatory.study import file_hash, read_csv, read_json, write_csv, write_json
from wide_transfer import live_action_memory_report as design
from wide_transfer.verify import ROOT
from wide_transfer.verify_delayed_joint_reply_report import authenticated_members


MANIFEST = ROOT / 'wide_transfer/live-action-memory-replay-manifest.json'


def prepare(sources, report, verified):
    original = read_json(sources)
    official = read_json(report)
    hosted = authenticated_members(official, ('arms.csv', 'cells.csv', 'verdict.json'))
    if any((verified/'report'/name).read_bytes()!=payload for name,payload in hosted.items()):
        raise ValueError('the authenticated hosted report must match the independently rebuilt report')
    records = []
    for draw in (design.study.ENGINEERING, *design.study.DRAWS):
        member = f'draw-{draw}.csv'
        source_name = 'engineering' if draw == design.study.ENGINEERING else f'source-{draw}'
        archive = original[f'{design.BASE}-{source_name}']
        path = verified/'sources'/member
        if path.read_bytes()!=authenticated_members(archive, (member,))[member]:
            raise ValueError('the intended replay target must come from the authenticated archive')
        records.append(dict(draw=draw, artifact=archive['id'], zip_sha256=archive['sha256'], csv_sha256=file_hash(path),
                            replayed_records=len(read_csv(path))))
    write_json(MANIFEST, dict(registration=design.lock(), report=official['id'], report_sha256=official['sha256'],
                              records=records))


def manifest():
    registered = read_json(MANIFEST)
    draws = (design.study.ENGINEERING, *design.study.DRAWS)
    if registered['registration']!=design.lock() or tuple(row['draw'] for row in registered['records'])!=draws:
        raise ValueError('the replay must use the same registered draws and frozen learner')
    return registered


def replay(draw, file, output):
    registered = manifest()
    expected = next(row for row in registered['records'] if row['draw']==draw)
    actual = file_hash(file)
    if actual!=expected['csv_sha256'] or len(read_csv(file))!=expected['replayed_records']:
        raise ValueError(f'the independently reproduced source differs for draw {draw}')
    output.mkdir(parents=True, exist_ok=True)
    write_json(output/f'replay-{draw}.json', dict(expected, byte_exact=True, replay_sha256=actual))


def assemble(source, output):
    registered = manifest()
    files = sorted(source.rglob('replay-*.json'))
    received = [read_json(path) for path in files]
    expected = [dict(row, byte_exact=True, replay_sha256=row['csv_sha256']) for row in registered['records']]
    if sorted(received, key=lambda row: row['draw'])!=sorted(expected, key=lambda row: row['draw']):
        raise ValueError('require an independent exact replay receipt for every original draw')
    output.mkdir(parents=True, exist_ok=True)
    write_csv(output/'verified-sources.csv', expected)
    write_json(output/'verification.json', dict(registration=registered['registration'], report=registered['report'],
               report_sha256=registered['report_sha256'], source_zip_count=len(expected), exact_replays=len(received),
               records=sum(row['replayed_records'] for row in expected if row['draw']!=design.study.ENGINEERING),
               engineering_records=expected[0]['replayed_records']))


if __name__ == '__main__':
    cli = argparse.ArgumentParser(description=__doc__)
    stage = cli.add_subparsers(dest='stage', required=True)
    setup = stage.add_parser('prepare')
    setup.add_argument('--sources', type=Path, required=True)
    setup.add_argument('--report', type=Path, required=True)
    setup.add_argument('--verified', type=Path, required=True)
    stage.add_parser('matrix')
    match = stage.add_parser('check')
    match.add_argument('--draw', type=int, required=True)
    match.add_argument('--file', type=Path, required=True)
    match.add_argument('--output', type=Path, required=True)
    receipt = stage.add_parser('assemble')
    receipt.add_argument('--source', type=Path, required=True)
    receipt.add_argument('--output', type=Path, required=True)
    options = vars(cli.parse_args())
    task = options.pop('stage')
    if task == 'matrix':
        import json

        print(json.dumps([row['draw'] for row in manifest()['records']]))
    else:
        {'prepare': prepare, 'check': replay, 'assemble': assemble}[task](**options)
