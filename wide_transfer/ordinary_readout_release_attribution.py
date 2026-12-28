"""Attribute signed gain to fresh numeric proposals, carryover and repair time."""

import argparse
from collections import Counter, defaultdict
from math import isclose
from pathlib import Path

from confirmatory.study import read_csv, write_csv
from wide_transfer import approval_freshness_attribution as freshness
from wide_transfer import live_ordinary_readout_credit_external as design


PHASES = freshness.PHASES


def fallback_stage(trace, change, clock):
    fitting = [trial for trial in trace['trials'] if change <= trial['start'] <= clock]
    if not fitting:
        return 'before_current_attempt'
    last = fitting[-1]
    if clock < last['start'] + last['fit_charge']:
        return 'during_fitting'
    if clock < last['finish']:
        return 'during_entry'
    if last['approval']:
        return 'after_withdrawal'
    if last['failed_repair_challenge'] or last['status'] == 'probe_loss':
        return 'after_pressure_decline'
    return 'after_entry_decline' if last['audit_charge'] else 'after_fitting_decline'


def measure(rows, panel):
    aggregate, stages = defaultdict(Counter), defaultdict(Counter)
    for row in rows:
        change = row['switch']
        for arm, trace in row['arms'].items():
            numeric_starts = {event['start'] for event in trace['binding_events'] if event.get('numeric_nomination')
                              and event.get('numeric_screen') and event['accepted']}
            approved = [trial for trial in trace['trials'] if trial['approval'] and trial['route'] == panel.study.learner.live.TAG
                        and trial['start'] in numeric_starts]
            fresh = [trial for trial in approved if trial['start'] >= change and trial['repair_challenges']
                     and trial['finish'] <= row['clocks']['final']]
            first = min(fresh, key=lambda trial: trial['finish'], default=None)
            if first:
                wait, fit, entry = first['start'] - change, first['fit_charge'], first['audit_charge']
                if wait + fit + entry != first['finish'] - change:
                    raise ValueError('the cost components must recover the exact time to release')
            for phase in PHASES:
                sample = trace['scores'][phase]
                clock = row['clocks'][phase]
                key = row['family'], row['law'], arm, phase
                totals = aggregate[key]
                totals.update(draws=1, active=int(sample['active']), gain=sample['gain'])
                if sample['active']:
                    stage = freshness.stages(row, trace, panel.FAMILIES[row['family']].baseline, phase)
                    active = max((trial for trial in trace['trials'] if trial['approval'] and trial['finish'] <= clock),
                                 key=lambda trial: trial['finish'])
                    numeric = active in approved
                    totals['active_numeric'] += numeric
                    stage = f'{stage}_numeric' if numeric else f'{stage}_inherited'
                else:
                    stage = fallback_stage(trace, change, clock)
                stages[key, stage].update(histories=1, gain=sample['gain'])
                if first:
                    totals.update(eventual_fresh_numeric=1, fresh_numeric=int(first['finish'] <= clock),
                                  no_wait=int(first['finish'] - wait <= clock), wait=wait, fit=fit, entry=entry)
    return aggregate, stages


def summarize(directory):
    official = {(row['family'], row['law'], row['arm']): row
                for row in read_csv(directory / 'report' / 'cells.csv') if row['family'] != design.REFUSAL}
    totals, stages = measure(freshness.verified_rows(design, directory), design)
    if set(totals) != {(*key, phase) for key in official for phase in PHASES}:
        raise ValueError('require all signed non-refusal cells at all three clocks')
    for (family, law, arm, phase), value in sorted(totals.items()):
        count = value['draws']
        signed = official[family, law, arm]
        if (count != int(signed['draws']) or value['active'] != int(signed[f'{phase}_active'])
                or value['fresh_numeric'] != int(signed[f'fresh_numeric_{phase}'])
                or not isclose(value['gain'] / count, float(signed[f'{phase}_gain']), rel_tol=0., abs_tol=1e-12)):
            raise ValueError('the attribution must recover the authorized assessment and numeric approvals')
        releases = value['eventual_fresh_numeric']
        yield dict(family=family, law=law, arm=arm, phase=phase, draws=count, active=value['active'],
                   active_numeric=value['active_numeric'], gain=value['gain'] / count,
                   **{field: value[field] for field in ('eventual_fresh_numeric', 'fresh_numeric', 'no_wait')},
                   **{f'mean_{field}': value[field] / releases if releases else None for field in ('wait', 'fit', 'entry')})
    for ((family, law, arm, phase), stage), value in sorted(stages.items()):
        draws = totals[family, law, arm, phase]['draws']
        yield dict(family=family, law=law, arm=arm, phase=phase, stage=stage, draws=draws, histories=value['histories'],
                   gain_contribution=value['gain'] / draws)


if __name__ == '__main__':
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument('--verified-report', type=Path, required=True)
    cli.add_argument('--output', type=Path, required=True)
    args = cli.parse_args()
    args.output.mkdir(parents=True, exist_ok=True)
    rows = tuple(summarize(args.verified_report))
    write_csv(args.output / 'numeric-release-clock.csv', [row for row in rows if 'stage' not in row])
    write_csv(args.output / 'numeric-release-stages.csv', [row for row in rows if 'stage' in row])
