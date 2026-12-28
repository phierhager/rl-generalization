"""Attribute first post-edit archive attempts in signed development ledgers."""
import argparse
from collections import Counter
from csv import DictReader
import gzip
from itertools import product
import json
from pathlib import Path
from statistics import mean, median

from confirmatory.study import file_hash, write_csv
from wide_transfer import recurrent_archive_transforms_development as study
from wide_transfer.monitored_composition_evaluation import live_at

STAGES = ('no_incumbent', 'no_withdrawal', 'no_archive_attempt', 'scout_rejected',
          'confirmation_rejected', 'pressure_rejected', 'authentication_failed',
          'entry_rejected', 'released_identity', 'released_transform')


def first_archive(row, arm):
    ledger = row['arms'][arm]
    switch, cutoff = row['switch'], row['clocks'][-1]
    if live_at(ledger['timeline'], switch-1) is None:
        return 'no_incumbent', None
    alarm = next((v['time'] for v in ledger['alarms'] if switch <= v['time'] <= cutoff), None)
    if alarm is None:
        return 'no_withdrawal', None
    attempt = next((v for v in ledger['receipt']['attempts'] if alarm <= v['start'] <= cutoff
                    and v['finish'] <= cutoff and v['fitted'].get('archive_candidates')), None)
    if attempt is None:
        return 'no_archive_attempt', None
    fit = attempt['fitted']
    evidence = fit['archive_evidence']
    if any(not event[5] for event in evidence):
        stage = 'authentication_failed'
    elif fit['archive_selected']:
        if not attempt['approved']:
            stage = 'entry_rejected'
        else:
            stage = 'released_transform' if fit['archive_changed'] else 'released_identity'
    elif fit['archive_pressure_veto']:
        stage = 'pressure_rejected'
    elif any(event[0] == 'confirm' for event in evidence):
        stage = 'confirmation_rejected'
    else:
        stage = 'scout_rejected'
    approved = stage.startswith('released')
    return stage, (fit['archive_charge'], attempt['finish']-switch if approved else None)


def report(source, custody, output):
    with custody.open(newline='', encoding='utf-8') as receipts:
        hashes = {row['name']: row['payload_sha256'] for row in DictReader(receipts)}
    records = []
    for family, law in product(study.PANELS, study.LAWS):
        if law == 'stationary':
            continue
        name = f'{family}-{law}'
        path = source/f'{name}.jsonl.gz'
        if file_hash(path) != hashes[f'recurrent-archive-transforms-source-{name}']:
            raise ValueError(f'signed source changed for {name}')
        with gzip.open(path, 'rt', encoding='utf-8') as file:
            rows = list(map(json.loads, file))
        if [(r['family'], r['regime'], r['draw']) for r in rows] != [(family,law,d) for d in study.DRAWS]:
            raise ValueError(f'draw roster changed for {name}')
        for arm in study.ARMS[1:]:
            counts = Counter()
            charges, delays = [], []
            for row in rows:
                stage, times = first_archive(row, arm)
                counts[stage] += 1
                if times is not None:
                    charge, delay = times
                    charges.append(charge)
                    if delay is not None:
                        delays.append(delay)
            records.append(dict(family=family, law=law, arm=arm, draws=len(rows),
                                median_release_delay=median(delays) if delays else None,
                                mean_archive_charge=mean(charges) if charges else None,
                                **{stage: counts[stage] for stage in STAGES}))
    write_csv(output, records)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--source', type=Path, required=True)
    parser.add_argument('--custody', type=Path, required=True)
    parser.add_argument('--output', type=Path, required=True)
    args = parser.parse_args()
    report(args.source, args.custody, args.output)
