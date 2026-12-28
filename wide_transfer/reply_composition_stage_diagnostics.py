"""Summarize composition and recovery stages from verified qualification shards."""

import argparse
from collections import Counter, defaultdict
import gzip
import json
from pathlib import Path
from statistics import median

from confirmatory.study import write_csv


def mid(values):
    return median(values) if values else None


def describe(family, law, arm, records):
    route_counts = Counter()
    outcomes = Counter()
    alarms, repair_delays, fit_charges, audit_charges = [], [], [], []
    rapid_delays, rapid_fits = [], []
    for row, history in records:
        start, early, final = row['switch'], row['clocks']['early'], row['clocks']['final']
        trials = history['trials']
        initial = trials[0]
        route_counts[initial['route'] or 'unresolved'] += 1
        outcomes['first_paired_probe'] += bool(initial['paired_probe_episodes'])
        outcomes['first_serial_labeled_prediction'] += initial['structured_candidate'] == 'compiled_serial_labeled_replies'
        outcomes['first_approval'] += initial['approval']
        outcomes['first_serial_approval'] += initial['serialized_approval']
        outcomes['raw_loss'] += history['any_raw_loss']

        alarm = next((time for time, _ in history['alarms'] if start <= time <= final), None)
        if alarm is not None:
            alarms.append(alarm - start)
        postchange = [trial for trial in trials[1:] if start <= trial['start'] and trial['finish'] <= final]
        outcomes['post_edit_attempt'] += bool(postchange)
        outcomes['short_survey_attempt'] += any(trial['short_frame_episodes'] for trial in postchange)
        outcomes['pressure_decline'] += any(trial['failed_repair_challenge'] for trial in postchange)
        approved = next((trial for trial in postchange if trial['approval']), None)
        if approved is None:
            continue
        outcomes['post_edit_approval'] += 1
        outcomes['approval_by_early'] += approved['finish'] <= early
        outcomes['approval_serialized'] += approved['serialized_approval']
        repair_delays.append(approved['finish'] - start)
        fit_charges.append(approved['fit_charge'])
        audit_charges.append(approved['audit_charge'])
        if approved['short_frame_episodes'] and approved['reused'] and approved['fit_resets'] < 30:
            rapid_delays.append(approved['finish'] - start)
            rapid_fits.append(approved['fit_charge'])
            outcomes['rapid_approval_by_early'] += approved['finish'] <= early

    fields = ('first_paired_probe', 'first_serial_labeled_prediction', 'first_approval', 'first_serial_approval',
              'raw_loss', 'post_edit_attempt', 'short_survey_attempt', 'pressure_decline', 'post_edit_approval',
              'approval_by_early', 'approval_serialized', 'rapid_approval_by_early')
    return dict(family=family, law=law, arm=arm, draws=len(records), initial_routes=json.dumps(route_counts, sort_keys=True),
                **{field: outcomes[field] for field in fields}, alarms=len(alarms), median_alarm_delay=mid(alarms),
                median_repair_delay=mid(repair_delays), median_repair_fit=mid(fit_charges), median_repair_audit=mid(audit_charges),
                rapid_approvals=len(rapid_delays), median_rapid_delay=mid(rapid_delays), median_rapid_fit=mid(rapid_fits))


def measurements(directory):
    cells, seen = defaultdict(list), set()
    for path in sorted(directory.glob('*.jsonl.gz')):
        with gzip.open(path, 'rt', encoding='utf-8') as source:
            for line in source:
                row = json.loads(line)
                identity = row['family'], row['law'], row['draw']
                if identity in seen:
                    raise ValueError('duplicate qualification draw')
                seen.add(identity)
                for arm, history in row['arms'].items():
                    if not history.get('refused'):
                        cells[identity[:2] + (arm,)].append((row, history))
    if len(cells) != 112 or len({len(records) for records in cells.values()}) != 1:
        raise ValueError('stage analysis requires a balanced protected panel')
    return [describe(*key, records) for key, records in sorted(cells.items())]


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('verified_shards', type=Path)
    parser.add_argument('--output', type=Path, required=True)
    args = parser.parse_args()
    write_csv(args.output, measurements(args.verified_shards))
