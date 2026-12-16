"""Authenticate the hosted development report and replay every registered draw."""

import argparse
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

from confirmatory.study import file_hash, read_json, write_csv, write_json
from wide_transfer import observation_latent_excitation_report as report
from wide_transfer.verify_delayed_joint_reply_report import authenticated_members


def verify(metadata, official, output, workers):
    source = output / 'sources'
    source.mkdir(parents=True, exist_ok=True)
    study = report.study
    expected = {f'{report.BASE}-source-{draw}': draw for draw in study.DRAWS}
    expected[f'{report.BASE}-engineering'] = study.ENGINEERING
    if set(expected) != set(metadata):
        raise ValueError('require every authenticated development and engineering archive')
    receipts = []
    for name, draw in expected.items():
        member = f'draw-{draw}.csv'
        signed = metadata[name]
        path = source / member
        path.write_bytes(authenticated_members(signed, (member,))[member])
        receipts.append(dict(draw=draw, artifact=signed['id'], zip_sha256=signed['sha256'], csv_sha256=file_hash(path)))

    report.assemble(source, output / 'report')
    hosted = authenticated_members(official, ('arms.csv', 'cells.csv', 'verdict.json'))
    if any((output / 'report' / name).read_bytes() != payload for name, payload in hosted.items()):
        raise ValueError('authenticated CSVs must reproduce the complete hosted report')
    print('Authenticated every source archive and rebuilt the report. Replaying all draws.', flush=True)

    replays = output / 'replays'
    replays.mkdir(exist_ok=True)
    with ProcessPoolExecutor(max_workers=workers) as pool:
        for receipt in receipts:
            draw = receipt['draw']
            rows = [row for batch in pool.map(study.evaluate, study.cases(draw, 1)) for row in batch]
            name = f'draw-{draw}.csv'
            local = replays / name
            write_csv(local, rows)
            actual = file_hash(local)
            if actual != receipt['csv_sha256']:
                raise ValueError(f'the independent replay differs for draw {draw}')
            receipt.update(byte_exact=True, replayed_records=len(rows), replay_sha256=actual)
            print(draw, len(rows), 'records match', flush=True)

    write_csv(output / 'verified-sources.csv', receipts)
    write_json(output / 'verification.json', dict(registration=report.lock(), report=official['id'],
               report_sha256=official['sha256'], source_zip_count=len(receipts), exact_replays=len(receipts),
               records=sum(row['replayed_records'] for row in receipts if row['draw'] != study.ENGINEERING),
               engineering_records=next(row['replayed_records'] for row in receipts if row['draw'] == study.ENGINEERING)))


if __name__ == '__main__':
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument('--sources', type=Path, required=True)
    cli.add_argument('--report', type=Path, required=True)
    cli.add_argument('--output', type=Path, required=True)
    cli.add_argument('--workers', type=int, default=4)
    args = cli.parse_args()
    verify(read_json(args.sources), read_json(args.report), args.output, args.workers)
