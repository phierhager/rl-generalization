"""Attribute authenticated held-out gain to availability, allocation and policy quality."""

import argparse
from collections import Counter, defaultdict
from pathlib import Path
from statistics import median

from confirmatory.study import read_csv, write_csv
from wide_transfer import approval_freshness_attribution as freshness
from wide_transfer import observation_live_credit_transfer_external as design
from wide_transfer.observation_live_credit_development import live


PHASES = 'early', 'sampled', 'final'
ROUTES = 'credit', 'fresh_screen', 'archive_screen', 'inherited', 'retreat'


def clock_stage(row, trace, events, phase):
    score = trace['scores'][phase]
    if not score['active']:
        return 'retreat', 0., 0.
    clock = row['clocks'][phase]
    latest = max((trial for trial in trace['trials'] if trial['approval'] and trial['finish'] <= clock),
                 key=lambda trial: trial['finish'])
    event = events.get(latest['start'])
    if latest['route'] != live.TAG or not event or not event['accepted']:
        return 'inherited', score['share'], score['gain']
    mode = event['mode']
    if mode == 'credit':
        return 'credit', score['share'], score['gain']
    return ('fresh_screen' if mode == 'fresh' else 'archive_screen'), score['share'], score['gain']


def measure(records):
    cells, clocks = defaultdict(Counter), defaultdict(Counter)
    trials, screens, incidents = defaultdict(list), [], []
    for row in records:
        family, law, draw, change = (row[key] for key in ('family', 'law', 'draw', 'switch'))
        width = design.ceiling(family, law) - design.FAMILIES[family].baseline
        for arm, trace in row['arms'].items():
            key = family, law, arm
            totals = cells[key]
            totals['draws'] += 1
            events = {event['start']: event for event in trace['binding_events']}
            started_after_edit = [trial for trial in trace['trials'] if trial['start'] >= change]
            credit_starts = {start for start, event in events.items() if event['mode'] == 'credit' and event['accepted']}
            approvals = [trial for trial in trace['trials'] if trial['approval']]
            credit_approvals = [trial for trial in approvals if trial['route'] == live.TAG and trial['start'] in credit_starts]
            for label, start in (('before', lambda at: at < change), ('after', lambda at: at >= change)):
                fitting = [event for event in events.values() if start(event['start'])]
                totals[label+'_screened'] += any(fitting)
                totals[label+'_positive_fit'] += any('credit' in dict(event['measured']) for event in fitting)
                totals[label+'_nominated_credit'] += any(start(at) for at in credit_starts)
                totals[label+'_approved_credit'] += any(start(trial['start']) for trial in credit_approvals)
            totals['postedit_attempted'] += bool(started_after_edit)
            postedit = [trial for trial in approvals if trial['start'] >= change]
            if postedit:
                first = min(postedit, key=lambda trial: trial['finish'])
                trials[key].append((first['finish']-change, first['fit_charge'], first['audit_charge']))
            finals = ('raw_loss', 'assessment_loss', 'paid_loss', 'scope_failure')
            assessment = [phase for phase in PHASES if trace['scores'][phase]['raw_loss']]
            operating = trace['any_raw_loss']
            for name, count in zip(finals, (operating, bool(assessment), trace['paid_loss'], trace['scope_failure']), strict=True):
                totals[name] += count
            if operating or assessment or trace['paid_loss'] or trace['scope_failure']:
                alarm = min((at for at, reason in trace['alarms'] if reason == 'raw_loss'), default=None)
                incidents.append(dict(family=family, law=law, draw=draw, arm=arm, operating=operating,
                                      assessment=' '.join(assessment), paid=trace['paid_loss'], scope=trace['scope_failure'],
                                      raw_loss_alarm=alarm if operating else None))
            for phase in PHASES:
                clock = row['clocks'][phase]
                clocked, score = clocks[key, phase], trace['scores'][phase]
                route, share, gain = clock_stage(row, trace, events, phase)
                if score['active'] != (route != 'retreat') or share != score['share'] or gain != score['gain']:
                    raise ValueError('active stage attribution must preserve the registered score')
                clocked[route] += 1
                clocked[route, 'gain'] += gain
                clocked['share'] += share
                clocked['any_new_approval'] += any(trial['finish'] <= clock for trial in postedit)
                clocked['new_credit_approval'] += any(trial['start'] >= change and trial['finish'] <= clock
                                                      for trial in credit_approvals)
            for event in events.values():
                values = dict(event['measured'])
                if 'credit' in values:
                    approved = any(trial['start'] == event['start'] for trial in credit_approvals)
                    scores = trace['scores']['final']
                    control = row['arms'][design.study.CONTROL]['scores']['final']
                    screens.append(dict(family=family, law=law, draw=draw, arm=arm, start=event['start'],
                                        postedit=event['start'] >= change, selected=event['mode'],
                                        accepted=event['accepted'], approved_credit=approved,
                                        relative_screen_margin=(values['credit'] - values['fresh']) / width,
                                        final_service_lift=scores['gain']-control['gain']))
    return cells, clocks, trials, screens, incidents


def summarize(records, official):
    cells, clocks, trials, screens, incidents = measure(records)
    stages, phases = [], []
    if set(cells) != set(official):
        raise ValueError('each protected registered cell needs a matching descriptive attribution')
    for key, counts in sorted(cells.items()):
        family, law, arm = key
        cell = official[key]
        labels = dict(family=family, law=law, arm=arm)
        draws = counts['draws']
        if draws != int(cell['draws']) or counts['raw_loss'] != int(cell['operating_raw_histories']):
            raise ValueError('the decomposed records must reproduce the roster and the operating-loss count')
        times = [median(values) for values in zip(*trials[key], strict=True)] if trials[key] else [None] * 3
        stages.append(dict(labels, **counts, median_first_repair=times[0], median_first_fit=times[1], median_first_audit=times[2]))
        for phase in PHASES:
            stage = clocks[key, phase]
            route_gains = {route+'_gain': stage[route, 'gain']/draws for route in ROUTES}
            gain = sum(route_gains.values())
            active = draws - stage['retreat']
            share = stage['share']/draws
            if active != int(cell[f'{phase}_active']) or abs(gain-float(cell[f'{phase}_gain'])) > 1e-12:
                raise ValueError('the decomposed records must reproduce the registered gain and availability')
            if phase != 'sampled' and stage['new_credit_approval'] != int(cell[f'credit_approved_by_{phase}']):
                raise ValueError('the decomposed records must reproduce the registered approval counts')
            phases.append(dict(labels, phase=phase, draws=draws, gain=gain, active=active,
                               new_approval=stage['any_new_approval'], credit_approval=stage['new_credit_approval'],
                               mean_operating_share=share, gain_when_assigned=gain/share if share else None,
                               availability_gap=1-active/draws, allocation_gap=active/draws-share, quality_gap=share-gain,
                               **{route+'_active': stage[route] for route in ROUTES}, **route_gains))
    return stages, phases, screens, incidents


if __name__ == '__main__':
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument('--verified-report', type=Path, required=True)
    cli.add_argument('--output', type=Path, required=True)
    args = cli.parse_args()
    official = {(row['family'], row['law'], row['arm']): row for row in read_csv(args.verified_report/'report'/'cells.csv')
                if row['family'] != design.REFUSAL}
    records = freshness.verified_rows(design, args.verified_report)
    args.output.mkdir(parents=True, exist_ok=True)
    files = ('stages', 'availability', 'matched-screen', 'incidents')
    for name, rows in zip(files, summarize(records, official), strict=True):
        write_csv(args.output/f'{name}.csv', rows)
