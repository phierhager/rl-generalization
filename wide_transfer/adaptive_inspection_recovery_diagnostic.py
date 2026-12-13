"""Locate missed inspection repairs in the prespecified independent replay shards."""

import argparse
from collections import Counter, defaultdict
from csv import DictReader
from pathlib import Path
from statistics import mean

from confirmatory.study import write_csv
from wide_transfer import adaptive_readout_study as study
from wide_transfer.observable_cycle_archive_diagnostic import source_rows
from wide_transfer.panel import REGIMES
from wide_transfer.recurrent_failure_budget_development import FIT_CHARGE, TOTAL


SHARDS = 0, 11, 23
FAMILY = study.MEMORY_FAMILY
ARM = study.ARMS[-1]


def measure(row):
    switch, cutoff = row['switch'], row['clocks'][-1]
    ledger = row['arms'][ARM]
    receipt = ledger['receipt']
    alarms = [time for time, _ in receipt['alarms'] if switch <= time <= cutoff]
    attempts = [item for item in receipt['attempts'] if item['start'] >= switch and item['finish'] <= cutoff]
    success = [entry for entry in attempts if entry['approved']]
    budget = None
    if attempts:
        cap = study.FAMILIES[FAMILY].horizon+1
        budget = min(FIT_CHARGE, TOTAL-100*cap-attempts[0]['start'])
    if success:
        status = 'fresh_release'
    elif not alarms:
        status = 'no_alarm'
    elif not attempts:
        status = 'no_repair_attempt'
    elif not any(item['fitted'].get('readout_fit_resets', 0) for item in attempts):
        status = 'no_readout_fit'
    else:
        status = 'fit_without_release'
    return dict(regime=row['regime'], draw=row['draw'], status=status, first_available_fit_charge=budget,
                delay_to_alarm=min(alarms)-switch if alarms else None,
                late_exposure=ledger['scores']['sampled']['offered_disagreement'],
                final_exposure=ledger['scores']['final']['offered_disagreement'])


def report(archives, receipts, output):
    with receipts.open(newline='', encoding='utf-8') as stream:
        inventory = {int(row['shard']): row for row in DictReader(stream)
                     if row['family'] == FAMILY and row['engineering'] == 'False'}
    groups = defaultdict(list)
    signature = study.lock()
    for shard in SHARDS:
        for row in source_rows(archives, inventory[shard], shard, signature, registration=study, family=FAMILY):
            if row['regime'] in REGIMES and row['regime'] != 'stationary':
                groups[row['regime']].append(measure(row))
    summary = []
    for law, rows in sorted(groups.items()):
        if len({row['draw'] for row in rows}) != len(rows) or len(rows) != 64:
            raise ValueError('each changed law must include all draws from the three prespecified shards')
        counts = Counter(row['status'] for row in rows)
        release = [row for row in rows if row['status'] == 'fresh_release']
        failed = [row for row in rows if row['status'] != 'fresh_release']
        metrics = {}
        for label, selected in (('release', release), ('failure', failed)):
            for key in ('delay_to_alarm','first_available_fit_charge'):
                values = [item[key] for item in selected if item[key] is not None]
                metrics[f'{label}_mean_{key}'] = mean(values) if values else None
                metrics[f'{label}_count_{key}'] = len(values)
        summary.append(dict(regime=law, draws=len(rows), sampled_exposure=sum(row['late_exposure'] for row in rows),
                            final_exposure=sum(row['final_exposure'] for row in rows), **metrics,
                            **{key: counts[key] for key in ('fresh_release', 'no_alarm', 'no_repair_attempt',
                                                           'no_readout_fit', 'fit_without_release')}))
    write_csv(output, summary)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ('--archives', '--receipts', '--output'):
        parser.add_argument(name, required=True, type=Path)
    args = parser.parse_args()
    report(args.archives, args.receipts, args.output)
