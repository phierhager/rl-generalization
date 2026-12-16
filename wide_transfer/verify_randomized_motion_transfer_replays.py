"""Reproduce sampled histories and all operating losses from the frozen external panel."""

import argparse
import gzip
import json
from concurrent.futures import ProcessPoolExecutor
from csv import DictReader, DictWriter
from hashlib import sha256
from math import isclose
from pathlib import Path
from zipfile import ZipFile

from confirmatory.study import file_hash
from wide_transfer import randomized_motion_transfer_external as design

ENGINEERING_SHA256 = '1fb52c3562da119f8bbf15a157435cb2d13537334cd2170b5c06a0608510b1a2'


def compare(actual, expected, path=()):
    if isinstance(expected, dict) and type(actual) == dict and expected.keys() == actual.keys():
        return [diff for name in expected for diff in compare(actual[name], expected[name], path + (name,))]
    if isinstance(expected, list) and type(actual) == list and len(expected) == len(actual):
        return [diff for index, (found, old) in enumerate(zip(actual, expected))
                for diff in compare(found, old, path + (str(index),))]
    if type(expected) == type(actual) and expected == actual:
        return []
    field = '.'.join(path)
    if (type(expected) == type(actual) == float and path[-1] in ('log_evidence', 'calibration')
            and 'witness' in path and 'motion_surveys' in path and isclose(expected, actual, abs_tol=1e-12, rel_tol=0.)):
        return [(field, abs(expected - actual))]
    raise ValueError(f'{field}: {expected!r} != {actual!r}')


def replay(item):
    purposes, line = item
    expected = json.loads(line)
    key = expected['family'], expected['law'], expected['draw']
    actual = design.study.compare(design, key)
    blob = (json.dumps(actual, separators=(',', ':'), sort_keys=True, allow_nan=False) + '\n').encode()
    try:
        diffs = compare(json.loads(blob), expected)
        error = ''
    except ValueError as exc:
        error, diffs = str(exc), []
    record = dict(family=key[0], law=key[1], draw=key[2], registered_sha256=sha256(line).hexdigest(),
                  replay_sha256=sha256(blob).hexdigest(), byte_exact=blob==line,
                  diagnostic_deltas=len(diffs), largest_absolute_delta=max((amount for _,amount in diffs), default=0.),
                  fields='|'.join(sorted({k.split('.')[-1] for k,_ in diffs})), substantive_error=error)
    return (purposes, record, expected)


def write(path, rows):
    with path.open('w') as target:
        writer = DictWriter(target, sorted(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('engineering_zip', type=Path)
    parser.add_argument('extracted_shards', type=Path)
    parser.add_argument('output', type=Path)
    parser.add_argument('--workers', type=int, default=4)
    args = parser.parse_args()
    if file_hash(args.engineering_zip) != ENGINEERING_SHA256:
        raise ValueError('the engineering ZIP differs from the original hosted artifact')
    receipt_path = design.ROOT / 'wide_transfer/randomized-motion-transfer-external-signed-sources.csv'
    with receipt_path.open(newline='') as source:
        signed = {f"{row['family']}-{row['law']}-{row['shard']}.jsonl.gz": row['sha256']
                  for row in DictReader(source)}
    shards = {p.name: p for p in args.extracted_shards.rglob('*.jsonl.gz')}
    if shards.keys() != signed.keys() or len(signed) != 180:
        raise ValueError('provide all 180 signed scientific shards')

    jobs = []
    with ZipFile(args.engineering_zip) as contents:
        jobs.extend((('engineering',), gzip.decompress(contents.read(member)))
                    for member in sorted(contents.namelist()) if member.endswith('.gz'))
    for name, shard in sorted(shards.items()):
        if file_hash(shard) != signed[name]:
            raise ValueError(f'wrong payload for {name}')
        with gzip.open(shard, 'rb') as source:
            for index, line in enumerate(source):
                row = json.loads(line)
                purposes = []
                if not index and shard.name.endswith(('-0.jsonl.gz','-5.jsonl.gz')):
                    purposes.append('science')
                if any(arm.get('any_raw_loss', False) for arm in row['arms'].values()):
                    purposes.append('loss')
                if purposes:
                    jobs.append((purposes, line))
    print(f'Replaying {len(jobs)} histories.', flush=True)
    with ProcessPoolExecutor(max_workers=args.workers) as workers:
        results = list(workers.map(replay, jobs))
    rows = [dict(record, cohort=kind) for kinds, record, _ in results for kind in kinds if kind != 'loss']
    losses = [
        dict(record, edit=row['switch'], arm=arm, had_raw_loss=outcome['any_raw_loss'],
             alarm=outcome['alarm'], final_active=outcome['scores']['final']['active'],
             paid_loss=outcome['paid_loss'], scope_failure=outcome['scope_failure'])
        for kinds, record, row in results if 'loss' in kinds for arm,outcome in sorted(row['arms'].items())
    ]
    if len(rows) != 90 or len(losses) != 17 * len(design.study.ARMS):
        raise ValueError('expected 30 engineering, 60 scientific and 17 operating-loss histories')
    args.output.mkdir(parents=True, exist_ok=True)
    write(args.output / 'independent-replays.csv', rows)
    write(args.output / 'operating-loss-replays.csv', losses)
    for cohort in ('engineering','science','loss'):
        selected = [record for kinds,record,_ in results if cohort in kinds]
        print(cohort,len(selected),'exact',sum(item['byte_exact'] for item in selected),
              'diagnostic only',sum(bool(item['diagnostic_deltas']) for item in selected),
              'max delta',max(item['largest_absolute_delta'] for item in selected))
        print('unexpected',[(item['law'],item['draw'],item['substantive_error'][:200])
                            for item in selected if item['substantive_error']])
    if any(record['substantive_error'] for _,record,_ in results):
        raise ValueError('independent replay differed outside numerical diagnostics')


if __name__ == '__main__':
    main()
