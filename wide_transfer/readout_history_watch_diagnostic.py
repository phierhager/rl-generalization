"""Replay early calibration and withdrawal on signed ordered-history service traces."""

import argparse
from collections import Counter, defaultdict
from csv import DictReader
from pathlib import Path
from statistics import median

from confirmatory.study import write_csv
from wide_transfer import predictable_lease_watch as adaptive
from wide_transfer import readout_history_development as study
from wide_transfer.observable_cycle_archive_diagnostic import source_rows
from wide_transfer.panel import REGIMES
from wide_transfer.readout_external_repair_delay import first_positive_charge


ARM = 'expanded_ordered'
SHARDS = 0, 11, 23


def examine(row):
    ledger = row['arms'][ARM]
    receipt = ledger['receipt']
    switch = row['switch']
    if not receipt['service']:
        return dict(service=False, early_approved=False, original=None, adaptive=None, fresh=False, wait=None)
    release, index, _ = receipt['service'][0]
    ordinary = study.disclosed.protected.capability(study.disclosed.TASKS[row['family']]).catalogue.ordinary
    audit = receipt['attempts'][index]['audit']['entry_evidence']
    floor = row['baseline']['value']
    count, _ = first_positive_charge(audit, floor, ordinary)
    entry = [value for mode, value, _, _ in audit if mode == ordinary][:count]
    original = next((time for time, _ in receipt['alarms'] if release <= time <= row['clocks'][-1]), None)
    cutoff = original if original is not None else row['clocks'][-1]
    checked = {start for start, _, _, mode, valid in receipt['reset_receipts']
               if mode == ordinary and all(accepted for _, accepted in valid)}
    early = None
    start = None
    watch = adaptive.PredictableReturn(release, entry, lambda: start)
    for start, _, finish, _, raw, _ in receipt['monitored']:
        if release <= start and finish <= cutoff and start in checked and raw >= floor and watch.add(raw):
            early = finish - switch
            break
    first_alarm = original - switch if original is not None else None
    fresh = any(attempt['start'] >= switch and attempt['approved'] for attempt in receipt['attempts'])
    post_alarm = [attempt for attempt in receipt['attempts'] if original is not None and attempt['start'] >= original]
    wait = post_alarm[0]['audit']['status'] if post_alarm else None
    return dict(service=True, early_approved=release < switch, original=first_alarm, adaptive=early,
                fresh=fresh, wait=wait)


def summarize(records, family, law):
    result = dict(family=family, law=law, draws=len(records), released=sum(row['service'] for row in records),
                  first_release_before_edit=sum(row['early_approved'] for row in records),
                  fresh_approvals=sum(row['fresh'] for row in records))
    for name in ('original', 'adaptive'):
        alarms = [row[name] for row in records if row[name] is not None]
        late = [alarm for alarm in alarms if alarm >= 0]
        result.update({name + '_alerts': len(alarms), name + '_before_edit': len(alarms) - len(late),
                       name + '_post_edit_median': median(late) if late else None})
    waits = Counter(row['wait'] for row in records)
    result.update(first_refit_approved=waits['approved'], first_refit_missing=waits['proposal_missing'],
                  first_refit_unresolved=waits['gain_unresolved'], no_refit=waits[None])
    return result


def report(archive, receipts, family, shard, output):
    with receipts.open(newline='', encoding='utf-8') as handle:
        source, = (row for row in DictReader(handle) if row['family'] == family and int(row['shard']) == shard
                   and row['engineering'] == 'False')
    groups = defaultdict(list)
    for row in source_rows(archive.parent, source, shard, study.lock(), registration=study, family=family):
        if row['regime'] in REGIMES:
            groups[row['regime']].append(dict(draw=row['draw'], **examine(row)))
    write_csv(output, [dict(family=family, law=law, **entry) for law, entries in groups.items() for entry in entries])


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ('archive', 'receipts', 'output'):
        parser.add_argument(f'--{name}', required=True, type=Path)
    parser.add_argument('--family', choices=study.NOMINATIONS, required=True)
    parser.add_argument('--shard', choices=SHARDS, required=True, type=int)
    report(**vars(parser.parse_args()))
