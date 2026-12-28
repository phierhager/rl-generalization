"""Measure which repair stages and approvals support authenticated transfer gain."""

import argparse
from collections import Counter, defaultdict
from pathlib import Path
from statistics import median

from confirmatory.study import write_csv
from wide_transfer import approval_freshness_attribution as freshness
from wide_transfer import observation_binding_transfer_external as design


def analyze(directory):
    cell_counts, delays = defaultdict(Counter), defaultdict(list)
    alarms, incidents = defaultdict(Counter), []
    phases = 'early', 'sampled', 'final'
    for row in freshness.verified_rows(design, directory):
        family, law, change = row['family'], row['law'], row['switch']
        for arm, trace in row['arms'].items():
            key = family, law, arm
            cell = cell_counts[key]
            approvals = [trial for trial in trace['trials'] if trial['approval']]
            beyond_edit = [trial for trial in approvals if trial['start'] >= change]
            events = trace['binding_events']
            source_starts = {event['start'] for event in events if event['source'] and event['accepted']}
            bound_starts = {event['start'] for event in events if event['mode'] == 'bound' and event['accepted']}
            bound = [trial for trial in beyond_edit if trial['start'] in bound_starts and trial['route'] == design.study.live.TAG]
            checked = [(finish, cause) for finish, cause in trace['alarms'] if finish >= change]
            cell['draws'] += 1
            cell['source_before'] += any(trial['finish'] <= change and trial['start'] in source_starts
                                         and trial['route'] == design.study.live.TAG for trial in approvals)
            cell['attempt_after'] += any(trial['start'] >= change for trial in trace['trials'])
            cell['binding_seen_after'] += any(event['binding'] and event['start'] >= change for event in events)
            cell['bound_nominated_after'] += any(start >= change for start in bound_starts)
            cell['bound_approved_after'] += bool(bound)
            if beyond_edit:
                first = beyond_edit[0]
                delays[key, 'first_approval'].append(first['finish'] - change)
                delays[key, 'start_of_first_approval'].append(first['start'] - change)
                delays[key, 'fitting_charge'].append(first['fit_charge'])
                delays[key, 'audit_charge'].append(first['audit_charge'])
            if bound:
                delays[key, 'first_bound'].append(bound[0]['finish'] - change)
            if checked:
                alarms[key][checked[0][1]] += 1
                delays[key, 'first_alarm'].append(checked[0][0] - change)
            for phase in phases:
                clock = row['clocks'][phase]
                if bound and bound[0]['finish'] <= clock:
                    cell[f'{phase}_bound_approved'] += 1
                if trace['scores'][phase]['active']:
                    last = next(trial for trial in reversed(approvals) if trial['finish'] <= clock)
                    live_bound = last['start'] in bound_starts and last['route'] == design.study.live.TAG
                    cell[f'{phase}_bound_active'] += live_bound
                    if live_bound:
                        cell[f'{phase}_bound_gain_sum'] += trace['scores'][phase]['gain']
            if (trace['any_raw_loss'] or trace['paid_loss'] or trace['scope_failure']
                    or any(score['raw_loss'] for score in trace['scores'].values())):
                loss_clocks = [finish - change for finish, cause in trace['alarms'] if cause == 'raw_loss']
                incidents.append(dict(family=family, law=law, arm=arm, draw=row['draw'],
                                      operating=trace['any_raw_loss'], paid=trace['paid_loss'], scope=trace['scope_failure'],
                                      first_detected_raw=min(loss_clocks, default=None),
                                      assessment_phases=' '.join(phase for phase in phases if trace['scores'][phase]['raw_loss'])))
    output = []
    for key, counts in sorted(cell_counts.items()):
        family, law, arm = key
        times = {f'median_{name}': median(delays[key, name]) if delays[key, name] else None for name in
                 ('first_approval', 'start_of_first_approval', 'fitting_charge', 'audit_charge', 'first_bound', 'first_alarm')}
        values = {f'{phase}_bound_gain': counts.pop(f'{phase}_bound_gain_sum', 0.) / counts['draws'] for phase in phases}
        for phase in phases:
            for name in ('bound_approved', 'bound_active'):
                counts.setdefault(f'{phase}_{name}', 0)
        output.append(dict(family=family, law=law, arm=arm, **counts, **times, **values))
    causes = [dict(family=family, law=law, arm=arm, cause=cause, first_alarms=count)
              for (family, law, arm), entries in sorted(alarms.items()) for cause, count in sorted(entries.items())]
    return output, causes, incidents


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--verified-report', type=Path, required=True)
    parser.add_argument('--output', type=Path, required=True)
    args = parser.parse_args()
    args.output.mkdir(parents=True, exist_ok=True)
    stages, alarms, incidents = analyze(args.verified_report)
    write_csv(args.output / 'stages.csv', stages)
    write_csv(args.output / 'alarms.csv', alarms)
    write_csv(args.output / 'incidents.csv', incidents)
    write_csv(args.output / 'freshness.csv', list(freshness.summarize(design, args.verified_report)))
