"""Separate measured service gains from post-edit repair coverage and timing."""

import argparse
from collections import defaultdict
from csv import DictReader
from pathlib import Path
from statistics import mean
from unittest.mock import patch

from confirmatory.study import write_csv
from wide_transfer import approval_freshness_attribution as verified
from wide_transfer import live_report_group_runner as scoring
from wide_transfer import quality_repair_reserve_study as study


def phases(row, trace):
    previous_edit = row['switch']
    trials = trace['trials']
    approved = [trial for trial in trials if trial['approval']]
    repairs = [trial for trial in approved if trial['start'] >= previous_edit and trial['repair_challenges']]
    probes = trace.get('quality_challengers', ())
    starts = {trial['start'] for trial in trials}
    selected = [probe for probe in probes if probe['stage'] == 'selected']
    handed_off = {probe['handoff']: probe['start'] for probe in selected if probe.get('handoff') in starts}
    first = min(repairs, key=lambda trial: trial['finish'], default=None)
    wait, work = None, None
    if first is not None:
        start = handed_off.get(first['start'], first['start'])
        wait = max(0, start - previous_edit)
        work = first['finish'] - max(start, previous_edit)
    clocks = row['clocks']
    result = dict(fresh_approvals=int(bool(repairs)), fresh_quality_approvals=sum(
        trial['start'] in handed_off for trial in repairs), postedit_attempts=sum(trial['start'] >= previous_edit
                                                                                 for trial in trials),
        voluntary_selected=len(selected), orphaned_upgrades=len(selected) - len(handed_off),
        postedit_challenges=sum(probe['start'] >= previous_edit for probe in probes),
        fresh_by_early=int(first is not None and first['finish'] <= clocks['early']),
        fresh_by_early_if_immediate=int(work is not None and work <= clocks['early'] - previous_edit),
        first_repair_wait=wait, first_repair_work=work, cumulative=trace['cumulative_gain'])
    for phase in verified.PHASES:
        active = trace['scores'][phase]['active']
        latest = max((trial for trial in approved if trial['finish'] <= clocks[phase]),
                     key=lambda trial: trial['finish'], default=None)
        if active and latest is None:
            raise ValueError('active service should trace to an approved candidate')
        fresh = bool(active and latest['start'] >= previous_edit and latest['repair_challenges'])
        gain = trace['scores'][phase]['gain']
        result.update({f'{phase}_gain': gain, f'{phase}_active': int(active), f'fresh_{phase}': int(fresh),
                       f'{phase}_gain_from_fresh': gain if fresh else 0.,
                       f'{phase}_gain_from_retained': gain if active and not fresh else 0.,
                       f'{phase}_gain_from_retreat': gain if not active else 0.})
    return result


def calculate(directory):
    with (directory / 'report' / 'cells.csv').open(encoding='utf-8', newline='') as file:
        official = {(row['family'], row['law'], row['arm']): row for row in DictReader(file)}
    histories = defaultdict(list)
    for row in verified.verified_rows(study, directory):
        for arm, trace in row['arms'].items():
            histories[row['family'], row['law'], arm].append(phases(row, trace))
    for (family, law, arm), group in sorted(histories.items()):
        summary = {}
        for key, example in group[0].items():
            values = [row[key] for row in group if row[key] is not None]
            if key in ('first_repair_wait', 'first_repair_work') or not isinstance(example, int):
                summary[key] = mean(values) if values else None
            else:
                summary[key] = sum(values)
        cell = official[family, law, arm]
        counts = ('fresh_approvals', 'fresh_final', 'voluntary_selected', 'orphaned_upgrades',
                  *(f'{phase}_active' for phase in verified.PHASES))
        if len(group) != int(cell['draws']) or any(summary[key] != int(cell[key]) for key in counts):
            raise ValueError('individual repair histories must reproduce the signed cell counts')
        if any(abs(summary[f'{phase}_gain'] - float(cell[f'{phase}_gain'])) > 1.e-12 for phase in verified.PHASES):
            raise ValueError('individual approval stages must reproduce the signed gains at every clock')
        legacy = histories[family, law, study.LEGACY]
        with patch.object(scoring.metric, 'GAIN_TAIL', scoring.TAIL):
            paired = {f'{phase}_lift_over_original_quality': scoring.metric.bounded_lower(
                [candidate[f'{phase}_gain'] - original[f'{phase}_gain']
                 for candidate, original in zip(group, legacy, strict=True)]) for phase in verified.PHASES}
            paired['cumulative_lift_over_original_quality'] = scoring.metric.bounded_lower(
                [candidate['cumulative'] - original['cumulative']
                 for candidate, original in zip(group, legacy, strict=True)])
        yield dict(family=family, law=law, arm=arm, draws=len(group), **summary, **paired)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--verified-report', required=True, type=Path)
    parser.add_argument('--output', required=True, type=Path)
    args = parser.parse_args()
    write_csv(args.output, list(calculate(args.verified_report)))
