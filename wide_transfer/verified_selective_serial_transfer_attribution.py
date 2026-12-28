"""Attribute external gains and missed repairs from authenticated complete histories."""

import argparse
from collections import defaultdict
from csv import DictReader
from pathlib import Path
from statistics import mean

from confirmatory.study import write_csv
from wide_transfer import approval_freshness_attribution as audit
from wide_transfer import live_selective_serial_recovery_external as design
from wide_transfer.observed_serial_scope_timing import ALARM


def stages(row, trace):
    switch = row['switch']
    early = row['clocks']['early']
    events = [event for event in trace['binding_events'] if event['start'] >= switch]
    evaluated = [event.get('serial_reward_evidence', {}) for event in events]
    nominations = {event['start'] for event in events if event.get('directed_nomination')}
    admissions = [trial for trial in trace['trials'] if trial['approval'] and trial['repair_challenges']
                  and trial['start'] in nominations]
    successful = min(admissions, key=lambda trial: trial['finish'], default=None)
    first_alarm = min((time for time, _ in trace['alarms'] if time >= switch), default=None)
    first_frame_alarm = min((time for time, cause in trace['alarms'] if time >= switch and cause == ALARM), default=None)
    final = trace['scores']['final']
    active = max((trial for trial in trace['trials'] if final['active'] and trial['approval']
                  and trial['finish'] <= row['clocks']['final']), key=lambda trial: trial['finish'], default=None)
    layout = [settings for settings in evaluated if settings.get('layout')]
    fitted = [settings for settings in layout if settings.get('charge')]
    contrast = [settings for settings in fitted if settings.get('eligible')]
    return dict(fit_opportunities=len(events), already_high=sum(bool(event.get('skipped_high_gain')) for event in evaluated),
                layout_checks=sum('layout' in event for event in evaluated), valid_layouts=len(layout),
                directed_fits=len(fitted), contrast_eligible=len(contrast), nominations=len(nominations),
                layout_histories=int(bool(layout)), fit_histories=int(bool(fitted)),
                contrast_histories=int(bool(contrast)), nomination_histories=int(bool(nominations)),
                fresh_approval_histories=int(bool(admissions)), fresh_approvals=len(admissions),
                fresh_by_early=sum(trial['finish'] <= early for trial in admissions),
                selective_final_fresh=int(bool(active and active['start'] in nominations and active['repair_challenges'])),
                early_active=int(trace['scores']['early']['active']), final_active=int(final['active']),
                frame_alarms=sum(cause == ALARM for _, cause in trace['alarms']),
                charge=sum(event.get('charge', 0) for event in evaluated),
                detected=int(first_alarm is not None), detected_by_frame=int(first_frame_alarm is not None),
                alarm_delay=first_alarm - switch if first_alarm is not None else None,
                frame_delay=first_frame_alarm - switch if first_frame_alarm is not None else None,
                first_fit_wait=successful['start'] - switch if successful else None,
                first_fit_work=successful['fit_charge'] if successful else None,
                first_entry_work=successful['audit_charge'] if successful else None,
                cumulative=trace['cumulative_gain'], early_gain=trace['scores']['early']['gain'], final_gain=final['gain'])


def calculate(directory):
    with (directory / 'report' / 'cells.csv').open(encoding='utf-8', newline='') as file:
        official = {(r['family'], r['law'], r['arm']): r for r in DictReader(file)}
    groups = defaultdict(list)
    for row in audit.verified_rows(design, directory):
        for arm, trace in row['arms'].items():
            groups[row['family'], row['law'], arm].append(stages(row, trace))
    as_average = ('alarm_delay', 'frame_delay', 'first_fit_wait', 'first_fit_work', 'first_entry_work',
                  'cumulative', 'early_gain', 'final_gain')
    for (family, law, arm), histories in sorted(groups.items()):
        cell = official[family, law, arm]
        stats = {}
        for field in histories[0]:
            values = [history[field] for history in histories if history[field] is not None]
            stats[field] = (mean(values) if values else None) if field in as_average else sum(values)
        if (len(histories) != int(cell['draws'])
                or any(stats[field] != int(cell[field]) for field in ('selective_final_fresh', 'frame_alarms',
                                                                      'early_active', 'final_active'))
                or any(abs(stats[field] - float(cell[field])) > 1.e-12 for field in ('early_gain', 'final_gain'))):
            raise ValueError('the derived stages must reconcile to the verified live result')
        yield dict(family=family, law=law, arm=arm, draws=len(histories), **stats)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--verified-report', type=Path, required=True)
    parser.add_argument('--output', type=Path, required=True)
    args = parser.parse_args()
    write_csv(args.output, list(calculate(args.verified_report)))
