"""Attribute proposal, screening and recertification in the authenticated transfer study."""

import argparse
from collections import Counter, defaultdict
from pathlib import Path
from statistics import mean, median

from confirmatory.study import read_csv, write_csv
from wide_transfer import approval_freshness_attribution as freshness
from wide_transfer import observation_binding_external_timing as timing
from wide_transfer import observation_refit_transfer_external as design


PHASES = ('early', 'sampled', 'final')
ACTIVE_ROUTES = 'complete', 'partial', 'fresh', 'other'
SERVICE_TAG = design.study.development.live.live.TAG


def analyze(directory):
    official = {(row['family'], row['law'], row['arm']): row for row in read_csv(directory / 'report' / 'cells.csv')}
    counts, delays, screens = defaultdict(Counter), defaultdict(list), defaultdict(list)
    incidents, comparisons = [], []
    for row in freshness.verified_rows(design, directory):
        family, law, draw, change = (row[k] for k in ('family', 'law', 'draw', 'switch'))
        for arm, trace in row['arms'].items():
            key = family, law, arm
            status = counts[key]
            events = {event['start']: event for event in trace['binding_events']}
            prior = [trial for trial in trace['trials'] if trial['approval'] and trial['finish'] <= change]
            repaired = sorted((trial for trial in trace['trials'] if trial['approval'] and trial['start'] >= change),
                              key=lambda trial: trial['finish'])
            recent = [event for start, event in events.items() if start >= change]
            nominated = {event['start'] for event in recent if event['mode'] == 'complete' and event['accepted']}
            approved = [trial for trial in repaired if trial['route'] == SERVICE_TAG and trial['start'] in nominated]
            status['draws'] += 1
            status['prior_approved'] += bool(prior)
            status['repair_attempted'] += bool(recent)
            status['partial_found'] += any(event['binding'] for event in recent)
            status['bank_found'] += any(event.get('bank') for event in recent)
            status['full_nominated'] += any(event['mode']=='complete' and event['accepted'] for event in recent)
            status['full_approved'] += bool(approved)
            status['any_postedit_approval'] += bool(repaired)
            status['fit_spent'] += sum(event['charge'] for event in recent)
            for event in recent:
                values = dict(event['measured'])
                if 'fresh' in values:
                    for other in ('complete', 'partial'):
                        if other in values:
                            screens[key,other].append(values[other]-values['fresh'])
            if repaired:
                first = repaired[0]
                delays[key,'first_approval'].append(first['finish']-change)
                delays[key,'first_fit'].append(first['fit_charge'])
                delays[key,'first_audit'].append(first['audit_charge'])
            if approved:
                delays[key,'first_full'].append(approved[0]['finish']-change)
            all_approvals = sorted((trial for trial in trace['trials'] if trial['approval']), key=lambda trial: trial['finish'])
            for phase in PHASES:
                status[f'{phase}_full_approved'] += bool(approved and approved[0]['finish'] <= row['clocks'][phase])
                if not trace['scores'][phase]['active']:
                    continue
                last = next(trial for trial in reversed(all_approvals) if trial['finish'] <= row['clocks'][phase])
                event = events.get(last['start'], {})
                route = event.get('mode','other') if last['route']==SERVICE_TAG else 'other'
                status[f'{phase}_{route}_active'] += 1
                status[f'{phase}_{route}_gain'] += trace['scores'][phase]['gain']
                if phase == 'final' and route == 'complete' and last['start'] >= change:
                    control = row['arms'][design.study.FRESH]['scores']['final']
                    values = dict(event.get('measured', ()))
                    if 'fresh' in values and 'complete' in values:
                        scale = design.ceiling(family, law) - design.FAMILIES[family].baseline
                        screen = (values['complete'] - values['fresh'])/scale
                        assessed = trace['scores']['final']['gain'] - control['gain']
                        comparisons.append(dict(family=family,law=law,arm=arm,draw=draw,
                                                screen_difference=screen, assessment_difference=assessed,
                                                control_active=control['active'],raw_loss=trace['any_raw_loss']))
            phases = [phase for phase in PHASES if trace['scores'][phase]['raw_loss']]
            if trace['any_raw_loss'] or trace['scope_failure'] or trace['paid_loss'] or phases:
                raw_alarm = min((clock for clock,cause in trace['alarms'] if cause=='raw_loss'), default=None)
                renewals = [(finish,mode) for start,finish,mode,_,_,_,valid in trace['sequence_renewals']
                            if valid and raw_alarm is not None and change <= start <= finish <= raw_alarm]
                incidents.append(dict(family=family,law=law,arm=arm,draw=draw,operating=trace['any_raw_loss'],
                                      paid=trace['paid_loss'],scope=trace['scope_failure'],assessment=' '.join(phases),
                                      raw_loss_alarm=raw_alarm,postedit_completed_checks=len(renewals),
                                      first_raw_after_edit=raw_alarm-change if raw_alarm is not None else None))

    output=[]
    for (family,law,arm), totals in sorted(counts.items()):
        key = family,law,arm
        archived = official[key]
        times = {f'median_{stage}': median(delays[key,stage]) if delays[key,stage] else None
                 for stage in ('first_approval','first_full','first_fit','first_audit')}
        margins = {f'mean_{kind}_screen_difference': mean(screens[key,kind]) if screens[key,kind] else None
                   for kind in ('partial','complete')}
        rates = {f'{phase}_{route}_gain': totals.pop(f'{phase}_{route}_gain',0.)/totals['draws']
                 for phase in PHASES for route in ACTIVE_ROUTES}
        for phase in PHASES:
            for route in ACTIVE_ROUTES:
                totals.setdefault(f'{phase}_{route}_active', 0)
            active = sum(totals[f'{phase}_{route}_active'] for route in ACTIVE_ROUTES)
            gain = sum(rates[f'{phase}_{route}_gain'] for route in ACTIVE_ROUTES)
            if active != int(archived[f'{phase}_active']) or abs(gain - float(archived[f'{phase}_gain'])) > 1e-12:
                raise ValueError('stage attribution must reproduce the full gain and exposure of each scored cell')
        if (totals['early_full_approved'] != int(archived['bound_recertified_by_early'])
                or totals['final_full_approved'] != int(archived['bound_recertified_by_final'])):
            raise ValueError('all complete recertifications must match the frozen report')
        output.append(dict(family=family,law=law,arm=arm,**totals,**times,**margins,**rates))
    return output, incidents, comparisons


if __name__ == '__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--verified-report',type=Path,required=True)
    parser.add_argument('--output',type=Path,required=True)
    args=parser.parse_args()
    args.output.mkdir(parents=True,exist_ok=True)
    stages, incidents, comparisons = analyze(args.verified_report)
    write_csv(args.output/'stages.csv',stages)
    write_csv(args.output/'incidents.csv',incidents)
    write_csv(args.output/'matched-screen.csv',comparisons)
    write_csv(args.output/'freshness.csv',list(freshness.summarize(design,args.verified_report)))
    write_csv(args.output/'early-timing.csv',list(timing.measure(args.verified_report, design)))
