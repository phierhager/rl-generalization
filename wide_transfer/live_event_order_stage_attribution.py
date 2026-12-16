"""Attribute authenticated external gains to discovery, admission and repair stages."""

import argparse
from collections import Counter, defaultdict
from math import isclose
from pathlib import Path

from confirmatory.study import read_csv, write_csv
from wide_transfer import approval_freshness_attribution as freshness
from wide_transfer import live_event_order_external as design
from wide_transfer.live_event_order_development import backed_starts, live


ROUTES = 'retreat', 'inherited', 'fresh', 'credit', 'periodic', 'ordered', 'ordered_credit'
PHASES = freshness.PHASES


def route(trace, clock, phase, fits):
    if not trace['scores'][phase]['active']:
        return 'retreat'
    admission = max((trial for trial in trace['trials'] if trial['approval'] and trial['finish'] <= clock),
                    key=lambda trial: trial['finish'])
    event = fits.get(admission['start'])
    if admission['route'] != live.TAG or event is None or not event['accepted']:
        return 'inherited'
    mode = event['mode']
    if mode == 'group_ordered':
        return 'ordered'
    if mode.startswith('group_'):
        return 'periodic'
    if mode == 'credit' and event.get('ordered_queries', 0):
        return 'ordered_credit'
    return mode


def count_fits(events):
    ordered = [event for event in events if event.get('ordered')]
    group = [event for event in events if 'followup_positive' in event]
    first_positive = [event['fit_positive'] - event['followup_positive'] for event in group]
    return dict(fits=len(events), histories=bool(events),
                positive_first_block_histories=any(first_positive), positive_first_block_resets=sum(first_positive),
                positive_followup_histories=any(event['followup_positive'] for event in group),
                positive_followup_resets=sum(event['followup_positive'] for event in group),
                credit_candidate_histories=any('credit' in dict(event['measured']) for event in events),
                screen_accepted_histories=any(event['accepted'] for event in events),
                coherent_periodic_fits=sum(event['coherent'] for event in group),
                ordered_fits=len(ordered), ordered_histories=bool(ordered),
                ordered_queries=sum(event['ordered_queries'] for event in ordered),
                ordered_classes_exhausted=sum(event['ordered_survivors'] == 0 for event in ordered),
                ordered_nominations=sum(event['ordered_nomination'] for event in ordered),
                ordered_screen_passes=sum(event['accepted'] and event['mode'] == 'group_ordered' for event in ordered))


def measure(rows):
    totals, clocks = defaultdict(Counter), defaultdict(Counter)
    incidents = []
    for row in rows:
        family, law, draw, change = (row[key] for key in ('family', 'law', 'draw', 'switch'))
        floor = design.FAMILIES[family].baseline
        for arm, trace in row['arms'].items():
            key = family, law, arm
            counts = totals[key]
            counts['draws'] += 1
            fits = {event['start']: event for event in trace['binding_events']}
            initial = [event for start, event in fits.items() if start < change]
            later = [event for start, event in fits.items() if start >= change]
            for label, events in (('preedit', initial), ('postedit', later)):
                counts.update({f'{label}_{metric}': value for metric, value in count_fits(events).items()})
            ordered = {event['start'] for event in later if event['accepted'] and event['mode'] == 'group_ordered'}
            backed = backed_starts(later)
            approvals = [trial for trial in trace['trials'] if trial['approval']]
            fit_approvals = [trial for trial in approvals if trial['route'] == live.TAG]
            counts['ordered_offered'] += bool(ordered)
            counts['preedit_approval'] += any(trial['finish'] < change for trial in approvals)
            counts['postedit_attempt'] += any(trial['start'] >= change for trial in trace['trials'])
            counts['postedit_approval'] += any(trial['start'] >= change and trial['finish'] <= row['clocks']['final']
                                               for trial in approvals)
            for phase in ('early', 'final'):
                clock = row['clocks'][phase]
                counts[f'ordered_approved_by_{phase}'] += any(trial['start'] in ordered and trial['finish'] <= clock
                                                              for trial in fit_approvals)
                counts[f'event_backed_approved_by_{phase}'] += any(trial['start'] in backed and trial['finish'] <= clock
                                                                   for trial in fit_approvals)
            assessments = [phase for phase in PHASES if trace['scores'][phase]['raw_loss']]
            counts['operating_raw_histories'] += trace['any_raw_loss']
            counts['assessment_loss_histories'] += bool(assessments)
            if trace['any_raw_loss'] or assessments or trace['paid_loss'] or trace['scope_failure']:
                alarm = min((at for at, reason in trace['alarms'] if reason == 'raw_loss'), default=None)
                incidents.append(dict(family=family, law=law, arm=arm, draw=draw, operating=trace['any_raw_loss'],
                                      assessment=' '.join(assessments), raw_loss_alarm=alarm,
                                      paid=trace['paid_loss'], scope=trace['scope_failure']))
            for phase in PHASES:
                score = trace['scores'][phase]
                status = route(trace, row['clocks'][phase], phase, fits)
                stage = freshness.stages(row, trace, floor, phase)
                clock = clocks[key, phase]
                clock[status] += 1
                clock[status, 'gain'] += score['gain']
                clock[stage, 'gain'] += score['gain']
                clock['operating_share'] += score['share']
    return totals, clocks, incidents


def attribution(rows, official):
    counts, clocks, incidents = measure(rows)
    if set(counts) != set(official):
        raise ValueError('require the complete protected cell roster')
    stages, availability = [], []
    for key, record in sorted(counts.items()):
        family, law, arm = key
        total = record['draws']
        cell = official[key]
        checks = dict(record, ordered_preedit_fits=record['preedit_ordered_fits'],
                      ordered_postedit_fits=record['postedit_ordered_fits'],
                      ordered_postedit_queries=record['postedit_ordered_queries'],
                      ordered_classes_exhausted=record['postedit_ordered_classes_exhausted'])
        comparable = ('draws', 'ordered_preedit_fits', 'ordered_postedit_fits', 'ordered_postedit_queries',
                      'ordered_classes_exhausted', 'ordered_offered', 'ordered_approved_by_early',
                      'ordered_approved_by_final', 'event_backed_approved_by_early',
                      'event_backed_approved_by_final', 'operating_raw_histories', 'assessment_loss_histories')
        if any(checks[name] != int(cell[name]) for name in comparable):
            raise ValueError(f'attribution must reproduce the registered counts for {key}')
        labels = dict(family=family, law=law, arm=arm, draws=total)
        stages.append(dict(labels, **record))
        for phase in PHASES:
            clock = clocks[key, phase]
            active = total - clock['retreat']
            share = clock['operating_share'] / total
            gain = sum(clock[status, 'gain'] for status in ROUTES) / total
            if (sum(clock[status] for status in ROUTES) != total or active != int(cell[f'{phase}_active'])
                    or not isclose(gain, float(cell[f'{phase}_gain']), rel_tol=0, abs_tol=1e-12)):
                raise ValueError(f'attributed gains and routes must match the registered clock for {key}, {phase}')
            availability.append(dict(labels, phase=phase, gain=gain, active=active, mean_operating_share=share,
                                     availability_gap=1-active/total, allocation_gap=active/total-share,
                                     quality_gap=share-gain,
                                     **{status+'_draws': clock[status] for status in ROUTES},
                                     **{status+'_gain': clock[status, 'gain']/total for status in ROUTES},
                                     **{stage+'_gain': clock[stage, 'gain']/total for stage in freshness.STAGES
                                        if stage != 'fallback'}))
    return stages, availability, incidents


if __name__ == '__main__':
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument('--verified-report', type=Path, required=True)
    cli.add_argument('--output', type=Path, required=True)
    args = cli.parse_args()
    official = {(row['family'], row['law'], row['arm']): row
                for row in read_csv(args.verified_report / 'report' / 'cells.csv') if row['family'] != design.REFUSAL}
    values = attribution(freshness.verified_rows(design, args.verified_report), official)
    args.output.mkdir(parents=True, exist_ok=True)
    for name, rows in zip(('stages', 'availability', 'incidents'), values, strict=True):
        write_csv(args.output / f'{name}.csv', rows)
