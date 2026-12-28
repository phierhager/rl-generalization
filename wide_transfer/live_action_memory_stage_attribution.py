"""Reconcile held-out gains with active policy discovery and repair routes."""

import argparse
from collections import Counter
from math import isclose
from pathlib import Path

from confirmatory.study import read_csv, write_csv
from wide_transfer import approval_freshness_attribution as freshness
from wide_transfer import live_action_memory_external as design


def route(row, trace, phase, floor, fits, approvals):
    clock = row['clocks'][phase]
    stage = freshness.stages(row, trace, floor, phase)
    if stage == 'fallback':
        if any(approval['finish'] <= clock for approval in approvals):
            return 'fallback_after_approval'
        completed = [fit for fit in fits.values()
                     if row['switch'] <= fit['start'] and fit['start'] + fit['charge'] <= clock and fit.get('framed')]
        if any(fit['accepted'] for fit in completed):
            return 'fallback_after_accepted_frame'
        if completed:
            return 'fallback_after_frame_fit'
        return 'fallback_without_finished_frame_fit'
    if stage != 'fresh_approval':
        return stage
    approval = max((trial for trial in approvals if trial['finish'] <= clock), key=lambda trial: trial['finish'])
    fit = fits.get(approval['start'])
    if approval['route'] != design.study.learner.live.TAG or fit is None or not fit['accepted']:
        return 'fresh_without_accepted_frame'
    if fit.get('guided_nomination'):
        return 'fresh_guided_nomination'
    if fit.get('prior_queries'):
        return 'fresh_prior_queried'
    if fit.get('framed'):
        return 'fresh_frame_without_prior'
    return 'fresh_without_accepted_frame'


def summarize(verified):
    draws, active, total_gain, counts, gains, shares = (Counter() for _ in range(6))
    for row in freshness.verified_rows(design, verified):
        family, law = row['family'], row['law']
        floor = design.FAMILIES[family].baseline
        for arm, trace in row['arms'].items():
            fits = {event['start']: event for event in trace['binding_events']}
            approvals = [trial for trial in trace['trials'] if trial['approval']]
            for phase in freshness.PHASES:
                key = family, law, arm, phase
                score = trace['scores'][phase]
                stage = route(row, trace, phase, floor, fits, approvals)
                draws[key] += 1
                active[key] += score['active']
                total_gain[key] += score['gain']
                counts[key, stage] += 1
                gains[key, stage] += score['gain']
                shares[key, stage] += score['share']

    cells = {(row['family'], row['law'], row['arm']): row for row in read_csv(verified / 'report' / 'cells.csv')
             if row['family'] != design.REFUSAL}
    if {key[:3] for key in draws} != set(cells):
        raise ValueError('require every registered ordinary and adverse evaluation cell')
    for key, size in draws.items():
        family, law, arm, phase = key
        cell = cells[family, law, arm]
        if (size != int(cell['draws']) or active[key] != int(cell[f'{phase}_active'])
                or not isclose(total_gain[key] / size, float(cell[f'{phase}_gain']), rel_tol=0.0, abs_tol=1e-12)):
            raise ValueError(f'attribution must reproduce the hosted gain and activity for {key}')
    for (key, stage), histories in sorted(counts.items()):
        family, law, arm, phase = key
        size = draws[key]
        yield dict(family=family, law=law, arm=arm, phase=phase, stage=stage, histories=histories, draws=size,
                   contribution=gains[key, stage] / size, share_contribution=shares[key, stage] / size)


if __name__ == '__main__':
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument('--verified-report', type=Path, required=True)
    cli.add_argument('--output', type=Path, required=True)
    args = cli.parse_args()
    write_csv(args.output, list(summarize(args.verified_report)))
