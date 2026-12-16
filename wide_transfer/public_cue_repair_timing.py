"""Compute the early-clock effect of changing only the exact audit duration."""

import argparse
import gzip
import json
from pathlib import Path
from statistics import mean

from confirmatory.study import write_csv
from wide_transfer.public_cue_transfer_evaluation import DRAWS, PRIMARY
from wide_transfer.public_cue_transfer_external_tasks import RefractoryTelegraph, TELEGRAPH


LAWS = 'objective', 'observation', 'actions'
EXACT_RESET_COUNTS = (48, 27, 18, 17, 12, 11, 8)


def comparison(source, law):
    rows = []
    for path in sorted(source.rglob(f'{TELEGRAPH}-{law}-*.jsonl.gz')):
        with gzip.open(path, 'rt', encoding='utf-8') as stream:
            rows.extend(json.loads(line) for line in stream)
    rows.sort(key=lambda item: item['draw'])
    if tuple(row['draw'] for row in rows) != DRAWS:
        raise ValueError('the latency comparison requires all registered telegraph histories')

    timings = []
    for row in rows:
        result = row['arms'][PRIMARY]
        repair, = (trial for trial in result['trials'] if trial['approval'] and trial['start'] >= row['switch'])
        gain = result['scores']['final']['gain']
        actual = gain if repair['finish'] <= row['clocks']['early'] else 0.
        if not repair['reused'] or actual != result['scores']['early']['gain']:
            raise ValueError('the timing calculation requires a single repair and zero stale early gain')
        timings.append((row['clocks']['early'], row['switch'], repair['start'], repair['finish'],
                        repair['fit_charge'], repair['audit_charge'], gain))

    return [dict(law=law, exact_pressure_checks=count, draws=len(timings),
                 repair_start_delay=mean(start - switch for _, switch, start, _, _, _, _ in timings),
                 fitting_charge=mean(fit for _, _, _, _, fit, _, _ in timings),
                 original_audit_charge=mean(audit for _, _, _, _, _, audit, _ in timings),
                 early_offered=mean(gain if finish - (48 - count) * RefractoryTelegraph.horizon <= clock else 0.
                                    for clock, _, _, finish, _, _, gain in timings)) for count in EXACT_RESET_COUNTS]


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--source', type=Path, required=True)
    parser.add_argument('--output', type=Path, required=True)
    args = parser.parse_args()
    write_csv(args.output, [row for law in LAWS for row in comparison(args.source, law)])
