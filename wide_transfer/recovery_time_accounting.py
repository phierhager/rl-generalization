"""Measure how much earlier a recorded successful repair would have needed to finish."""

import argparse
import gzip
from hashlib import sha256
from io import BytesIO
import json
from pathlib import Path
from statistics import mean
from zipfile import ZipFile

from confirmatory.study import read_json, write_csv
from wide_transfer.public_cue_transfer_evaluation import bounded_lower


def signed_cell(inventory, prefix, family, law, lock, draws, shards):
    records = []
    for shard in range(shards):
        item = inventory[f'{prefix}-source-{family}-{law}-{shard}']
        archive = Path(item['path']).read_bytes()
        if len(archive) != item['bytes'] or sha256(archive).hexdigest() != item['sha256']:
            raise ValueError('the source ZIP must match the authenticated artifact inventory')
        stem = f'{family}-{law}-{shard}.jsonl'
        with ZipFile(BytesIO(archive)) as source:
            compressed = source.read(stem + '.gz')
            receipt = json.loads(source.read(stem + '.json'))
        subset = draws[shard::shards]
        if receipt != dict(lock=lock, draws=len(subset), sha256=sha256(compressed).hexdigest()):
            raise ValueError('a source receipt disagrees with the registered cohort')
        rows = [json.loads(line) for line in gzip.decompress(compressed).splitlines()]
        if [(row['family'], row['law'], row['draw']) for row in rows] != [(family, law, draw) for draw in subset]:
            raise ValueError('include every matched scientific draw exactly once')
        records.extend(rows)
    return records


def recorded_costs(rows, arm):
    for row in rows:
        observed = row['arms'][arm]
        recorded = observed['scores']
        attempts = [trial for trial in observed['trials'][1:] if trial['approval'] and row['switch'] <= trial['start']
                    and trial['finish'] <= row['clocks']['final']]
        if recorded['final']['active'] and attempts:
            last = attempts[-1]
            if last['finish'] != last['start'] + last['fit_charge'] + last['audit_charge']:
                raise ValueError('all times must be charged to the recorded fit or independent entry audit')
            yield recorded['early']['gain'], recorded['final']['gain'], row['clocks']['early'] - last['start'], last['audit_charge']
        else:
            yield recorded['early']['gain'], 0., -1, 0


def project(rows, arm, span):
    costs = tuple(recorded_costs(rows, arm))
    actual = [observed for observed, *_ in costs]
    yield dict(arm=arm, fitting_episodes=None, fitting_interactions=None, mode='recorded_early',
               draws=len(rows), gain=mean(actual), gain_lower=bounded_lower(actual), positive=sum(value > 0. for value in actual))
    for resets in range(49):
        fitting = resets * span
        projection = [gain if fitting + audit <= available else 0. for _, gain, available, audit in costs]
        yield dict(arm=arm, fitting_episodes=resets, fitting_interactions=fitting, mode='shifted_repair', draws=len(rows),
                   gain=mean(projection), gain_lower=bounded_lower(projection), positive=sum(value > 0. for value in projection))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('inventory', type=Path)
    parser.add_argument('--output', type=Path, required=True)
    args = parser.parse_args()
    from wide_transfer import observed_dynamics_evaluation as study
    from wide_transfer import observed_dynamics_external as design

    family, law = design.tasks.MAILBOX, 'observation'
    rows = signed_cell(read_json(args.inventory), design.BASE, family, law, design.lock(), study.DRAWS, study.SHARDS)
    span = design.FAMILIES[family].horizon
    write_csv(args.output, [row for arm in study.ARMS for row in project(rows, arm, span)])


if __name__ == '__main__':
    main()
