"""Reproduce the omission failure of archived roles in the noisy report study."""

import argparse
from collections import Counter, defaultdict
from csv import DictReader
from pathlib import Path

from confirmatory.study import write_csv
from wide_transfer import readout_role_repair as reused
from wide_transfer import repeated_readout_evidence as repeated
from wide_transfer import repeated_readout_study as study
from wide_transfer.observable_cycle_archive_diagnostic import source_rows
from wide_transfer.panel import REGIMES
from wide_transfer.readout_recovery_external_tasks import NoisySampleIntegration


SHARDS = 0, 11, 23
ARM, FAMILY = study.ARMS[-1], study.MEMORY_FAMILY


def examine(row):
    cutoff, switch = row['clocks'][-1], row['switch']
    previous = None
    report = []
    for attempt in row['arms'][ARM]['receipt']['attempts']:
        if attempt['finish'] > cutoff:
            break
        fit = attempt['fitted']
        if attempt['start'] >= switch and fit.get('warm_attempted'):
            if previous is None or previous[0][0][0] != repeated.TAG:
                raise ValueError('the inspected warm repair must refresh an admitted accumulated controller')
            layout, = repeated.archived_roles(previous)
            cues = tuple(role.cue for role in layout)
            if set(cues) != {NoisySampleIntegration.CALIBRATE, NoisySampleIntegration.QUERY}:
                raise ValueError('the diagnostic requires a calibration and a report producer')
            polarity = cues.index(NoisySampleIntegration.CALIBRATE)
            full, = fit['warm_full_resets']
            omissions = fit['warm_omissions']
            report.append(dict(complete=min(full) == reused.CHECK_RESETS, discarded=not fit['warm_validated'],
                               calibration_omission_hits=omissions[polarity], report_omission_hits=omissions[1-polarity]))
        if attempt['approved']:
            previous = attempt['rules']
    if len(report) != 1:
        raise ValueError('each audited draw must show its first attempted warm repair')
    return report[0]


def report(archives, receipts, output):
    with receipts.open(newline='', encoding='utf-8') as stream:
        index = {int(row['shard']): row for row in DictReader(stream)
                 if row['family'] == FAMILY and row['engineering'] == 'False'}
    signature = study.lock()
    groups = defaultdict(dict)
    laws = set(REGIMES)-{'stationary'}
    for shard in SHARDS:
        for row in source_rows(archives, index[shard], shard, signature, registration=study, family=FAMILY):
            if row['regime'] in laws:
                groups[row['regime']][row['draw']] = examine(row)
    if set(groups) != laws or any(len(rows) != 64 for rows in groups.values()):
        raise ValueError('each edit requires all 64 draws in the prespecified source shards')
    table = []
    for law, rows in sorted(groups.items()):
        attempts = list(rows.values())
        frequency = Counter(row['calibration_omission_hits'] for row in attempts)
        table.append(dict(regime=law, draws=len(attempts), complete_layouts=sum(row['complete'] for row in attempts),
                          warm_rejected=sum(row['discarded'] for row in attempts),
                          calibration_omission_nonzero=len(attempts)-frequency[0],
                          report_omission_nonzero=sum(bool(row['report_omission_hits']) for row in attempts),
                          **{f'calibration_omission_hits_{count}': frequency[count] for count in range(reused.CHECK_RESETS+1)}))
    write_csv(output, table)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ('--archives', '--receipts', '--output'):
        parser.add_argument(name, required=True, type=Path)
    args = parser.parse_args()
    report(args.archives, args.receipts, args.output)
