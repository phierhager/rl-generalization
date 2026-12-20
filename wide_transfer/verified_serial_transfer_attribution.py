"""Count where the serial candidate pipeline advanced in authenticated histories."""

import argparse
from collections import Counter, defaultdict
from pathlib import Path

from confirmatory.study import write_csv
from wide_transfer import live_serial_readout_development as learner
from wide_transfer import live_serial_readout_transfer_external as design
from wide_transfer.approval_freshness_attribution import stages, verified_rows


EVENTS = ('offers_considered', 'layout', 'probe', 'dependence', 'decision_contrast', 'offer', 'nomination', 'approval')
FINAL = ('serial_fresh', 'serial_fresh_unverified', 'serial_crossing', 'serial_carried_checked', 'serial_carried_unchecked')
PHASES = 'before_edit', 'after_edit'


def count(row):
    outcome = row['arms'][design.study.PRIMARY]
    active = outcome['scores']['final']['active']
    nominations = {event['start'] for event in outcome['binding_events'] if event.get('serial_nominated')}
    admitted = [trial for trial in outcome['trials'] if trial['approval']]
    completed = {trial['start'] for trial in admitted}
    measures = {phase: Counter(dict.fromkeys(EVENTS, 0)) for phase in PHASES}
    for event in outcome['binding_events']:
        phase = PHASES[event['start'] >= row['switch']]
        measures[phase]['offers_considered'] += 'serial_layout' in event
        measures[phase]['layout'] += bool(event.get('serial_layout'))
        measures[phase]['probe'] += event.get('serial_probe_lift', 0.) >= learner.serial.MIN_PROBE_ADVANTAGE
        measured = event.get('serial_covariance')
        measures[phase]['dependence'] += bool(measured) and max(measured) >= learner.MIN_COVARIANCE
        measures[phase]['decision_contrast'] += bool(event.get('serial_contrast'))
        measures[phase]['offer'] += bool(event.get('serial_offered'))
        measures[phase]['nomination'] += bool(event.get('serial_nominated'))
        measures[phase]['approval'] += event['start'] in completed and event['start'] in nominations
    final = None
    if active:
        latest = max((trial for trial in admitted if trial['finish'] <= row['clocks']['final']),
                     key=lambda trial: trial['finish'])
        if latest['start'] in nominations:
            floor = design.FAMILIES[row['family']].baseline
            stage = stages(row, outcome, floor, 'final')
            final = {
                'fresh_approval': 'serial_fresh', 'crossing_approval': 'serial_crossing',
                'carried_checked': 'serial_carried_checked', 'carried_unchecked': 'serial_carried_unchecked',
            }[stage]
            if final == 'serial_fresh' and not latest['repair_challenges']:
                final = 'serial_fresh_unverified'
    return measures, final


def summarize(directory):
    totals = defaultdict(Counter)
    for row in verified_rows(design, directory):
        per_phase, final = count(row)
        for phase, results in per_phase.items():
            measures = totals[row['family'], row['law'], phase]
            measures.update(results)
            measures['histories'] += 1
            for key, value in results.items():
                measures[f'{key}_histories'] += int(value > 0)
        measures = totals[row['family'], row['law'], 'final_clock']
        measures['histories'] += 1
        if final:
            measures[final] += 1
    for (family, law, phase), measures in sorted(totals.items()):
        if phase == 'final_clock':
            fields = {name: measures[name] for name in FINAL}
        else:
            fields = dict(measures)
        fields['histories'] = measures['histories']
        yield dict(family=family, law=law, phase=phase, **fields)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--verified-report', type=Path, required=True)
    parser.add_argument('--output', type=Path, required=True)
    args = parser.parse_args()
    write_csv(args.output, list(summarize(args.verified_report)))
