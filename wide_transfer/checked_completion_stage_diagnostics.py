"""Attribute external completion activation and repair from verified source histories."""

import argparse
from collections import Counter, defaultdict
import gzip
import json
from pathlib import Path
from statistics import median

from confirmatory.study import write_csv
from wide_transfer.checked_completion_evaluation import ARMS
from wide_transfer.checked_completion_external import FAMILIES
from wide_transfer.escalated_evidence_stage_diagnostics import PHASES, snapshot


def describe(group):
    labels, alarms = Counter(), Counter()
    counts = Counter()
    first_fit, first_audit, late_fix, archived_fix = [], [], [], []
    for row, item in group:
        switch, early, final = (row['switch'], row['clocks']['early'], row['clocks']['final'])
        first = item['trials'][0]
        first_fit.append(first['fit_charge'])
        first_audit.append(first['audit_charge'])
        labels[first['completion_status'] or first['route'] or 'unresolved'] += 1
        counts['initial_approval'] += first['approval']
        counts['initial_completion'] += first['completion_approval']
        counts['exposed'] += item['exposed']
        counts['raw_operating_loss'] += item['any_raw_loss']
        counts['approved_archive_attempts'] += sum(trial['approval'] and trial['reused'] for trial in item['trials'])
        counts['completion_retained_attempts'] += sum(trial['completion_retained'] for trial in item['trials'])
        for time, signal in item['alarms']:
            if switch <= time <= final:
                alarms[signal] += 1
        postchange = [trial for trial in item['trials'] if switch <= trial['start'] <= trial['finish'] <= final]
        counts['fresh_after_edit'] += bool(postchange)
        counts['declined_in_pressure'] += any(trial['failed_repair_challenge'] for trial in postchange)
        counts['spanning_approval'] += any(trial['approval'] and trial['start'] < switch <= trial['finish'] <= final
                                           for trial in item['trials'])
        accepted = next((trial for trial in postchange if trial['approval']), None)
        if accepted is not None:
            late_fix.append(accepted['finish'] - switch)
            counts['recovered_by_early'] += accepted['finish'] <= early
            counts['completion_after_edit'] += accepted['completion_approval']
            if accepted['completion_retained']:
                archived_fix.append(accepted['finish'] - switch)
    metrics = ('initial_approval', 'initial_completion', 'exposed', 'raw_operating_loss', 'approved_archive_attempts',
               'completion_retained_attempts', 'fresh_after_edit', 'declined_in_pressure', 'spanning_approval',
               'recovered_by_early', 'completion_after_edit')
    return dict(first_outcomes=json.dumps(labels, sort_keys=True), alarms=json.dumps(alarms, sort_keys=True),
                median_initial_fit=median(first_fit), median_initial_audit=median(first_audit),
                first_repairs=len(late_fix), median_first_repair=median(late_fix) if late_fix else None,
                archive_repairs=len(archived_fix), median_archive_repair=median(archived_fix) if archived_fix else None,
                **{metric: counts[metric] for metric in metrics})


def build(source):
    groups, seen = defaultdict(list), set()
    for path in sorted(source.glob('*.jsonl.gz')):
        with gzip.open(path, 'rt', encoding='utf-8') as stream:
            for line in stream:
                row = json.loads(line)
                identity = row['family'], row['law'], row['draw']
                if identity in seen or set(row['arms']) != set(ARMS):
                    raise ValueError('each draw and comparison arm must be authenticated exactly once')
                seen.add(identity)
                if FAMILIES[row['family']].qualified:
                    context = {name: row[name] for name in ('switch', 'clocks')}
                    for arm, item in row['arms'].items():
                        groups[(*identity[:2], arm)].append((context, item))
    if len(groups) != 112 or any(len(group) != 512 for group in groups.values()):
        raise ValueError('all protected conditions and registered draws are required')
    for (family, law, arm), group in sorted(groups.items()):
        phase_data = {f'{phase}_{name}': value for phase in PHASES for name, value in snapshot(group, phase).items()}
        yield dict(family=family, law=law, arm=arm, draws=len(group), **phase_data, **describe(group))


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('verified_sources', type=Path)
    parser.add_argument('--output', type=Path, required=True)
    args = parser.parse_args()
    write_csv(args.output, list(build(args.verified_sources)))
