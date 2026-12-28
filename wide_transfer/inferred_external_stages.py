"""Attribute transfer stages after the full signed inferred-program assessment."""

import argparse
from collections import defaultdict
import csv
import gzip
from itertools import groupby
import json
from pathlib import Path
from statistics import mean, median

from confirmatory.study import file_hash, read_json, write_csv
from wide_transfer import live_inferred_complete_programs_external as design


def authenticated(root):
    verification = read_json(root / 'verification.json')
    jobs = design.matrix()
    draws = sum(len(design.roster(job['task'], job['law'], job['shard'])) for job in jobs)
    if (verification['registration'] != design.lock() or verification['shards'] != len(jobs)
            or verification['matched_draws'] != draws or not verification['report']
            or verification['histories'] != verification['byte_exact']):
        raise ValueError('attribution requires the exact, completed first-assessment report')
    identities = set()
    with (root / 'signed-sources.csv').open(newline='', encoding='utf-8') as stream:
        receipts = sorted(csv.DictReader(stream), key=lambda receipt: (receipt['task'], receipt['law'], int(receipt['shard'])))
        for receipt in receipts:
            family, law, shard = receipt['task'], receipt['law'], int(receipt['shard'])
            source = root / 'source' / f'{family}-{law}-{shard}.jsonl.gz'
            if file_hash(source) != receipt['sha256']:
                raise ValueError('every attribution source must still match its authenticated archive')
            with gzip.open(source, 'rt', encoding='utf-8') as lines:
                rows = [json.loads(line) for line in lines]
            received = [(row['family'], row['law'], row['draw']) for row in rows]
            if received != design.roster(family, law, shard) or identities.intersection(received):
                raise ValueError('attribution must use each registered identity once')
            identities.update(received)
            yield from rows
    if len(identities) != draws:
        raise ValueError('analysis cannot proceed with a partial roster')


def recount(rows, arm, after_edit):
    counts = defaultdict(int)
    delay, fit_costs, audit_costs, alarm_delay, active_gains = [], [], [], [], []
    for row in rows:
        switch, clocks, trace = row['switch'], row['clocks'], row['arms'][arm]
        events = [event for event in trace['binding_events'] if (event['start'] >= switch) == after_edit]
        complete = [event for event in events if 'inferred_program' in event]
        recognized = [event for event in complete if event['inferred_readback']]
        proposed = {event['start']: event for event in recognized if event.get('inferred_nomination')}
        approvals = [trial for trial in trace['trials'] if trial['approval']]
        admitted = [trial for trial in approvals if trial['start'] in proposed]
        counts['attempts'] += len(events)
        counts['inferred_attempts'] += len(complete)
        counts['recognized'] += len(recognized)
        counts['affine_readbacks'] += sum(event['inferred_readback'] == 'AffineReadback' for event in recognized)
        counts['mask_readbacks'] += sum(event['inferred_readback'] == 'MaskReadback' for event in recognized)
        counts['target_screens'] += sum(event['inferred_program'].get('status') == 'target' for event in recognized)
        counts['declined_in_use'] += sum(event['inferred_program'].get('status') == 'readback_declined_in_use' for event in recognized)
        counts['nominated'] += len(proposed)
        counts['admitted'] += len(admitted)
        counts['archive_admitted'] += sum(proposed[trial['start']]['inferred_program'].get('archive') == 'offered' for trial in admitted)
        counts['readback_alarms'] += sum(cause == design.learner.checks.ALARM for time, cause in trace['alarms']
                                        if (time >= switch) == after_edit)
        counts['any_alarm'] += any((time >= switch) == after_edit for time, _ in trace['alarms'])
        if after_edit:
            onset = [time - switch for time, _ in trace['alarms'] if time >= switch]
            if onset:
                alarm_delay.append(min(onset))
        if admitted:
            first = min(admitted, key=lambda trial: trial['finish'])
            delay.append(first['finish'] - switch if after_edit else first['finish'])
            fit_costs.append(first['fit_charge'])
            audit_costs.append(first['audit_charge'])
            if after_edit:
                counts['early_fresh'] += int(first['finish'] <= clocks['early'])
        final = trace['scores']['final']
        if final['active']:
            last = max((trial for trial in approvals if trial['finish'] <= clocks['final']), key=lambda trial: trial['finish'])
            if (last['start'] >= switch) == after_edit:
                counts['final_active'] += 1
                counts['inferred_final_active'] += last['start'] in proposed
                active_gains.append(final['gain'])
    return dict(family=rows[0]['family'], law=rows[0]['law'], arm=arm, phase='current' if after_edit else 'before_edit',
                draws=len(rows), median_alarm=median(alarm_delay) if alarm_delay else None,
                median_inferred_admission=median(delay) if delay else None, median_fit=median(fit_costs) if fit_costs else None,
                median_audit=median(audit_costs) if audit_costs else None,
                mean_active_final_gain=mean(active_gains) if active_gains else None,
                **{name: counts[name] for name in ('attempts', 'inferred_attempts', 'recognized', 'affine_readbacks',
                    'mask_readbacks', 'target_screens', 'declined_in_use', 'nominated', 'admitted', 'archive_admitted',
                    'readback_alarms', 'any_alarm', 'early_fresh', 'final_active', 'inferred_final_active')})


def calculate(root):
    results = []
    for (family, _law), histories in groupby(authenticated(root), key=lambda row: (row['family'], row['law'])):
        if family != design.REFUSAL:
            rows = list(histories)
            results.extend(recount(rows, arm, after) for arm in design.study.ARMS for after in (False, True))
    return results


if __name__ == '__main__':
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument('--verified', type=Path, required=True)
    cli.add_argument('--output', type=Path, required=True)
    args = cli.parse_args()
    write_csv(args.output, calculate(args.verified))
