"""Recover missing source shards from the original public-cue qualification."""

import argparse
from concurrent.futures import ProcessPoolExecutor
from functools import partial
from itertools import product
from pathlib import Path

from confirmatory.study import file_hash, read_json, write_json
from online_study.__main__ import compressed_records, read_records
from wide_transfer import public_cue_transfer_evaluation as study
from wide_transfer import public_cue_transfer_external_panel as design
from wide_transfer.verify import ROOT


CONTROL = ROOT / 'wide_transfer/public-cue-transfer-external-recovery.json'


def configuration():
    payload = read_json(CONTROL)
    lock = design.lock()
    if (payload['lock'] != lock or payload['original_run'] != 49238708579
            or not payload['shards'] or not 1 <= payload['pieces'] <= 16):
        raise ValueError('recovery requires the original sealed qualification and missing roster')
    valid = {(job['task'], job['law'], job['shard']) for job in study.matrix(design)}
    keys = [(row['family'],row['law'],row['shard']) for row in payload['shards']]
    if len(keys) != len(set(keys)) or not set(keys) <= valid:
        raise ValueError('the recovery roster must be a subset of the original qualification')
    return payload


def plan():
    setting = configuration()
    pieces = [dict(row, piece=part) for row, part in product(setting['shards'], range(setting['pieces']))]
    return setting['shards'], pieces, setting['original_run']


def roster(family, law, shard, setting):
    if dict(family=family, law=law, shard=shard) not in setting['shards']:
        raise ValueError('this workflow may recover only missing source shards')
    with study.registration(design):
        return study.harness.roster(family, law, shard)


def generate(family, law, shard, piece, output):
    setting = configuration()
    expected = roster(family, law, shard, setting)
    if not 0 <= piece < setting['pieces']:
        raise ValueError('choose a registered shard piece')
    expected = expected[piece::setting['pieces']]
    output.mkdir(parents=True, exist_ok=True)
    path = output / f'{family}-{law}-{shard}-{piece}.jsonl.gz'
    evaluate = partial(study.evaluate_case, design.__name__)
    with ProcessPoolExecutor(max_workers=2) as pool, compressed_records(path) as emit:
        for row in pool.map(evaluate, expected):
            emit(row)
    write_json(path.with_suffix('.json'), dict(lock=setting['lock'], sha256=file_hash(path), draws=len(expected)))


def combine(family, law, shard, source, output):
    setting = configuration()
    expected = roster(family, law, shard, setting)
    records = {}
    for piece in range(setting['pieces']):
        name = f'{family}-{law}-{shard}-{piece}.jsonl.gz'
        path, = source.rglob(name)
        part = expected[piece::setting['pieces']]
        key = read_json(path.with_suffix('.json'))
        if key != dict(lock=setting['lock'], sha256=file_hash(path), draws=len(part)):
            raise ValueError('a recovered piece must match its registered receipt')
        for identity, record in zip(part, read_records(path), strict=True):
            if ((record['task'],record['law'],record['draw']) != identity or record['family'] != family
                    or set(record['arms']) != set(study.ARMS) or identity in records):
                raise ValueError('a recovered piece changed or duplicated an original draw')
            records[identity] = record
    output.mkdir(parents=True, exist_ok=True)
    path = output / f'{family}-{law}-{shard}.jsonl.gz'
    with compressed_records(path) as emit:
        for identity in expected:
            emit(records[identity])
    write_json(path.with_suffix('.json'), dict(lock=setting['lock'], sha256=file_hash(path), draws=len(expected)))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    operations = parser.add_subparsers(dest='mode',required=True)
    run = operations.add_parser('generate')
    merge = operations.add_parser('combine')
    for command in (run,merge):
        command.add_argument('--family',required=True)
        command.add_argument('--law',required=True)
        command.add_argument('--shard',type=int,required=True)
        command.add_argument('--output',type=Path,required=True)
    run.add_argument('--piece',type=int,required=True)
    merge.add_argument('--source',type=Path,required=True)
    values=vars(parser.parse_args())
    (generate if values.pop('mode')=='generate' else combine)(**values)


if __name__=='__main__':
    main()
