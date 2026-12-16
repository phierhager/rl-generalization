"""Use verified ledgers to measure how detection and auditing constrain early gain."""

import argparse
import gzip
import json
from csv import DictReader
from pathlib import Path
from statistics import mean, median

from confirmatory.study import file_hash, write_csv
from wide_transfer import recurrent_randomized_service_development as study
from wide_transfer.guarded_transfer import OPERATIONAL
from wide_transfer.verify import ROOT


WINDOW = study.transfer.EARLY_WINDOW
CUSTODY = ROOT/'wide_transfer'/'recurrent-randomized-service-signed-source-receipts.csv'


def optimistic(row, arm):
    ledger = row['arms'][arm]
    incumbent = ledger['scores'][study.PHASES[-1]]['incumbent']
    width = row['ceiling']-row['baseline']['value']
    switch = row['switch']
    if not incumbent['available']:
        return dict(incumbent=False, alarm=None, audited=0, audit_charge=None, old_gain=None,
                    without_fit=OPERATIONAL, without_either=OPERATIONAL)
    old_offer = incumbent['operation']*(incumbent['value']-row['baseline']['value'])/width
    old_gain = min(OPERATIONAL, max(0., old_offer))
    alarm = next((entry['time']-switch for entry in ledger['alarms'] if entry['time'] >= switch), None)
    approved = next((entry for entry in ledger['receipt']['attempts'] if entry['start'] >= switch and entry['approved']), None)
    cost = approved['finish']-approved['audit']['start'] if approved is not None else None
    stop = WINDOW if alarm is None else min(alarm, WINDOW)
    before = old_gain*stop/WINDOW
    return dict(incumbent=True, alarm=alarm, audited=int(cost is not None), audit_charge=cost, old_gain=old_gain,
                without_fit=before+OPERATIONAL*max(0, WINDOW-stop-(cost or 0))/WINDOW,
                without_either=before+OPERATIONAL*(WINDOW-stop)/WINDOW)


def report(source, output, custody):
    with custody.open(newline='', encoding='utf-8') as receipts:
        known = {row['name']: row for row in DictReader(receipts)}
    metrics = []
    for family, law in study.NOMINATIONS.items():
        name = f'recurrent-randomized-service-source-{family}-{law}'
        path = source/f'{family}-{law}.jsonl.gz'
        if file_hash(path) != known[name]['payload_sha256']:
            raise ValueError(f'signed ledger changed for {name}')
        with gzip.open(path, 'rt', encoding='utf-8') as ledger:
            sample = [json.loads(line) for line in ledger]
        for arm in study.ARMS:
            profile = [optimistic(row, arm) for row in sample]
            early = [row['arms'][arm]['scores'][study.PHASES[0]]['offered_value'] for row in sample]
            observed = [(value-row['baseline']['value'])/(row['ceiling']-row['baseline']['value'])
                        for value, row in zip(early, sample, strict=True)]
            timing = {key: [item[key] for item in profile if item[key] is not None] for key in (
                'alarm', 'audit_charge', 'old_gain')}
            metrics.append(dict(family=family, law=law, arm=arm, draws=len(sample),
                                incumbent=sum(item['incumbent'] for item in profile), alarm_draws=len(timing['alarm']),
                                audit_cost_draws=sum(item['audited'] for item in profile),
                                median_alarm=median(timing['alarm']) if timing['alarm'] else None,
                                median_audit_charge=median(timing['audit_charge']) if timing['audit_charge'] else None,
                                mean_current_law_incumbent_gain=mean(timing['old_gain']) if timing['old_gain'] else None,
                                observed_early=mean(observed), zero_fit=mean(item['without_fit'] for item in profile),
                                zero_fit_and_zero_audit=mean(item['without_either'] for item in profile)))
    write_csv(output, metrics)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--source', type=Path, required=True)
    parser.add_argument('--output', type=Path, required=True)
    parser.add_argument('--custody', type=Path, default=CUSTODY)
    args = parser.parse_args()
    report(args.source, args.output, args.custody)
