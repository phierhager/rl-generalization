"""Attribute timely withdrawals and operating losses in authenticated pressure histories."""

import argparse
from collections import defaultdict
from pathlib import Path
from statistics import median

from confirmatory.study import write_csv
from wide_transfer import clock_pressure_transfer_runner as study


ADVERSE = {'aliased', 'misdirected'}
CIRCUIT = 'command_pair_pressure_loss'


def observations(source):
    timing, incidents = defaultdict(list), []
    for path in sorted(source.glob('*.jsonl.gz')):
        if not any(f'-{law}-' in path.name for law in ADVERSE):
            continue
        for row in study.harness.read_records(path):
            edit = row['switch']
            pair = []
            for arm in study.ARMS:
                entry = row['arms'][arm]
                timely = study.timely(row, arm)
                cause = min((point, code) for point, code in entry['alarms'] if point >= edit)[1] if timely else None
                completed = [check[1] for check in entry['sequence_renewals'] if check[0] >= edit]
                pair.append((timely, cause, min(completed) - edit if completed else None))
                if entry['any_raw_loss']:
                    first_loss = min(point for point, code in entry['alarms'] if code == 'raw_loss')
                    incidents.append(dict(family=row['family'], law=row['law'], arm=arm, draw=row['draw'],
                                          delay=first_loss - edit,
                                          earlier_postedit_checks=sum(point < first_loss for point in completed)))
            timing[row['family'], row['law']].append(pair[:2])
    results = []
    for (family, law), group in sorted(timing.items()):
        for column, arm in enumerate((study.FULL, study.CHECKED_FULL)):
            arm_rows = [pair[column] for pair in group]
            delays = [lag for _, _, lag in arm_rows if lag is not None]
            results.append(dict(family=family, law=law, arm=arm, draws=len(group),
                                timely=sum(timely for timely, _, _ in arm_rows),
                                timely_circuit=sum(cause == CIRCUIT for _, cause, _ in arm_rows),
                                timely_other=sum(timely and cause != CIRCUIT for timely, cause, _ in arm_rows),
                                first_check_observed=len(delays), median_first_check=median(delays) if delays else None,
                                timely_when_other_missed=sum(pair[column][0] and not pair[1 - column][0] for pair in group)))
    return results, incidents


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--source', type=Path, required=True)
    parser.add_argument('--output', type=Path, required=True)
    args = parser.parse_args()
    timing, incidents = observations(args.source)
    args.output.mkdir(parents=True, exist_ok=True)
    write_csv(args.output / 'alarm-attribution.csv', timing)
    write_csv(args.output / 'incident-timing.csv', incidents)
