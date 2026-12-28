"""Locate discovery, entry and repair delays in the verified live recipe panel."""

import argparse
from collections import Counter, defaultdict
from math import isclose
from pathlib import Path

from confirmatory.study import read_csv, write_csv
from wide_transfer import approval_freshness_attribution as freshness
from wide_transfer import live_additive_recipe_external as design


PHASES = freshness.PHASES
ABLATIONS = ('without_wait', 'without_fitting', 'without_entry')


def operating_stage(row, trace, phase, recipe_starts):
    clock, switch = row['clocks'][phase], row['switch']
    floor = design.FAMILIES[row['family']].baseline
    if trace['scores'][phase]['active']:
        stage = freshness.stages(row, trace, floor, phase)
        trial = max((trial for trial in trace['trials'] if trial['approval'] and trial['finish'] <= clock),
                    key=lambda trial: trial['finish'])
        return f'{stage}_recipe' if trial['start'] in recipe_starts else f'{stage}_other'

    started = [trial for trial in trace['trials'] if switch <= trial['start'] <= clock]
    if not started:
        return 'fallback_before_current_attempt'
    trial = started[-1]
    if clock < trial['start'] + trial['fit_charge']:
        return 'fallback_during_fitting'
    if clock < trial['finish']:
        return 'fallback_during_entry'
    if trial['approval']:
        return 'fallback_after_withdrawal'
    if trial['failed_repair_challenge'] or trial['status'] == 'probe_loss':
        return 'fallback_after_pressure_loss'
    if trial['status'] == 'mode_mismatch':
        return 'fallback_after_mode_mismatch'
    return 'fallback_after_entry_decline' if trial['audit_charge'] else 'fallback_after_fitting_decline'


def measure(rows):
    totals, stages = defaultdict(Counter), defaultdict(Counter)
    for row in rows:
        switch, final = row['switch'], row['clocks']['final']
        for arm, trace in row['arms'].items():
            key = row['family'], row['law'], arm
            recipe_starts = {event['start'] for event in trace['binding_events']
                             if event.get('recipe_nomination') and event['accepted']}
            trials = [trial for trial in trace['trials'] if trial['start'] >= switch and trial['approval']
                      and trial['finish'] <= final and trial['start'] in recipe_starts
                      and trial['route'] == design.study.learner.live.TAG]
            first = min(trials, key=lambda trial: trial['finish'], default=None)
            if first is not None:
                wait, fit, entry = first['start'] - switch, first['fit_charge'], first['audit_charge']
                if wait + fit + entry != first['finish'] - switch:
                    raise ValueError('the release clock must equal the sum of its measured stage charges')
            for phase in PHASES:
                clock = row['clocks'][phase]
                score = trace['scores'][phase]
                count = totals[key, phase]
                count.update(draws=1, active=int(score['active']), aggregate_gain=score['gain'])
                stage = operating_stage(row, trace, phase, recipe_starts)
                stages[key, phase, stage].update(histories=1, gain=score['gain'])
                if first is None:
                    continue
                count.update(eventual_recipe_release=1, wait_total=wait, fitting_total=fit, entry_total=entry,
                             released=int(first['finish'] <= clock))
                for name, removed in zip(ABLATIONS, (wait, fit, entry), strict=True):
                    count[name] += first['finish'] - removed <= clock
    return totals, stages


def summarize(verified):
    official = {(row['family'], row['law'], row['arm']): row
                for row in read_csv(verified / 'report' / 'cells.csv') if row['family'] != design.REFUSAL}
    totals, stages = measure(freshness.verified_rows(design, verified))
    if set(totals) != {(key, phase) for key in official for phase in PHASES}:
        raise ValueError('require every registered non-refusal arm and clock')
    for (key, phase), values in sorted(totals.items()):
        family, law, arm = key
        cell = official[key]
        n = values['draws']
        if (n != int(cell['draws']) or values['active'] != int(cell[f'{phase}_active'])
                or values['released'] != int(cell[f'recipe_fresh_by_{phase}'])
                or not isclose(values['aggregate_gain'] / n, float(cell[f'{phase}_gain']), rel_tol=0.0, abs_tol=1e-12)):
            raise ValueError('availability and gain must reproduce the signed summary')
        releases = values['eventual_recipe_release']
        yield dict(family=family, law=law, arm=arm, phase=phase, draws=n, eventually_released=releases,
                   released_by_clock=values['released'], **{name: values[name] for name in ABLATIONS},
                   **{f'mean_{name}': values[f'{name}_total'] / releases if releases else None
                      for name in ('wait', 'fitting', 'entry')})
    for (key, phase, stage), values in sorted(stages.items()):
        family, law, arm = key
        n = totals[key, phase]['draws']
        yield dict(family=family, law=law, arm=arm, phase=phase, draws=n, stage=stage,
                   histories=values['histories'], gain_contribution=values['gain'] / n)


if __name__ == '__main__':
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument('--verified-report', type=Path, required=True)
    cli.add_argument('--output', type=Path, required=True)
    args = cli.parse_args()
    args.output.mkdir(parents=True, exist_ok=True)
    results = tuple(summarize(args.verified_report))
    write_csv(args.output / 'release-clock.csv', [record for record in results if 'stage' not in record])
    write_csv(args.output / 'release-stages.csv', [record for record in results if 'stage' in record])
