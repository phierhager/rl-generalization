"""Attribute verified post-edit candidate supply to the screen, release, and operating clocks."""

import argparse
from collections import defaultdict
from csv import DictReader
from math import isclose
from pathlib import Path
from statistics import mean

from confirmatory.study import write_csv
from wide_transfer import approval_freshness_attribution as verified
from wide_transfer import postedit_candidate_supply_development as study


def calculate(directory):
    path = directory / 'report' / 'cells.csv'
    with path.open(encoding='utf-8', newline='') as file:
        cells = {(r['family'], r['law'], r['arm']): r for r in DictReader(file)}
    grouped = defaultdict(list)
    for row in verified.verified_rows(study, directory):
        for arm, trace in row['arms'].items():
            stages = study.candidate_stages(row, trace)
            clocks = row['clocks']
            nominated = {event['start'] for event in trace['binding_events'] if event.get('witness_nominated')}
            accepted = [trial for trial in trace['trials'] if trial['approval'] and trial['start'] in nominated]
            first = min(accepted, key=lambda trial: trial['finish'], default=None)
            opportunity = min((event['start'] for event in trace['binding_events'] if event['start'] >= row['switch']),
                              default=None)
            grouped[row['family'], row['law'], arm].append(dict(stages, opportunity=opportunity is not None,
                time_to_screen_start=opportunity - row['switch'] if opportunity is not None else None,
                workload=first['finish'] - first['start'] if first else None,
                fits_before_early=first['finish'] <= clocks['early'] if first else False,
                fits_if_immediate=first['finish'] - first['start'] <= clocks['early'] - row['switch'] if first else False,
                early=trace['scores']['early']['gain'], final=trace['scores']['final']['gain'],
                active=trace['scores']['final']['active'], operating_loss=trace['any_raw_loss'],
                cumulative=trace['cumulative_gain']))
    for key, histories in sorted(grouped.items()):
        family, law, arm = key
        cell = cells[key]
        summaries = {field: sum(r[field] for r in histories) for field, value in histories[0].items() if isinstance(value, bool)}
        for name in ('postedit_screens', 'witness_screened', 'witness_nominated', 'witness_approved',
                     'early_fresh_witness', 'sampled_fresh_witness', 'final_fresh_witness'):
            if summaries[name] != int(cell[name]):
                raise ValueError('derived witness stages must reproduce the authenticated cell statistics')
        if len(histories) != int(cell['draws']) or not isclose(mean(r['final'] for r in histories),
                                                               float(cell['final_gain']), abs_tol=1.e-12):
            raise ValueError('derived witnesses must reproduce signed draw counts and final gains')
        means = {field: mean(values) if (values := [r[field] for r in histories if r[field] is not None]) else None
                 for field in ('time_to_screen_start', 'workload', 'first_approval_delay', 'early', 'final', 'cumulative')}
        yield dict(family=family, law=law, arm=arm, draws=len(histories), **summaries, **means)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--verified-report', required=True, type=Path)
    parser.add_argument('--output', required=True, type=Path)
    args = parser.parse_args()
    write_csv(args.output, list(calculate(args.verified_report)))
