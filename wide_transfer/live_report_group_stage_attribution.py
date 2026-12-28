"""Locate frozen live report-group gains and losses within the admission stages."""

import argparse
from collections import Counter, defaultdict
from pathlib import Path

from confirmatory.study import read_csv, write_csv
from wide_transfer import approval_freshness_attribution as freshness
from wide_transfer import live_report_group_external as design
from wide_transfer.live_report_group_development import binding, live, previous


PHASES = freshness.PHASES
ROUTES = 'retreat', 'inherited', 'fresh', 'credit', 'group'


def active_route(row, trace, events, phase):
    if not trace['scores'][phase]['active']:
        return 'retreat'
    clock = row['clocks'][phase]
    admission = max((trial for trial in trace['trials'] if trial['approval'] and trial['finish'] <= clock),
                    key=lambda trial: trial['finish'])
    event = events.get(admission['start'])
    if admission['route'] != live.TAG or not event or not event['accepted']:
        return 'inherited'
    mode = event['mode']
    return 'group' if mode.startswith('group_') else mode


def measure(rows):
    totals, clocks = defaultdict(Counter), defaultdict(Counter)
    incidents = []
    for row in rows:
        family, law, draw, change = (row[k] for k in ('family', 'law', 'draw', 'switch'))
        floor = design.FAMILIES[family].baseline
        for arm, trace in row['arms'].items():
            key = family, law, arm
            cells = totals[key]
            cells['draws'] += 1
            events = {event['start']: event for event in trace['binding_events']}
            initial = [event for start, event in events.items() if start < change]
            later = [event for start, event in events.items() if start >= change]
            cells['preedit_scouter_fits'] += len(initial)
            cells['preedit_fit_resets'] += sum(previous.base.SOURCE if event['source'] else binding.CURRENT
                                               for event in initial)
            cells['preedit_positive_scout_histories'] += any('credit' in dict(event['measured']) for event in initial)
            cells['preedit_screen_accepts'] += any(event['accepted'] for event in initial)
            cells['preedit_release'] += any(trial['approval'] and trial['finish'] < change for trial in trace['trials'])
            cells['postedit_attempts'] += any(trial['start'] >= change for trial in trace['trials'])
            group_fits = [event for event in later if 'followup_positive' in event]
            nominations = {event['start'] for event in group_fits if event['accepted'] and event['mode'].startswith('group_')}
            approvals = [trial for trial in trace['trials'] if trial['approval'] and trial['start'] in nominations
                         and trial['route'] == live.TAG]
            cells['scout_cohorts'] += len(group_fits)
            cells['scout_histories'] += bool(later)
            cells['positive_scout_histories'] += any('credit' in dict(event['measured']) for event in later)
            cells['earlier_groups'] += sum(event['matches'] > 0 for event in group_fits)
            cells['proposed_groups'] += sum(event['binding'] for event in group_fits)
            cells['coherent_scouts'] += sum(event['coherent'] for event in group_fits)
            cells['coherent_positive_scouts'] += sum(event['coherent'] and event['followup_positive'] > 0 for event in group_fits)
            cells['total_followup_positive'] += sum(event['followup_positive'] for event in group_fits)
            cells['group_nominations'] += bool(nominations)
            cells['group_admissions'] += any(trial['finish'] <= row['clocks']['final'] for trial in approvals)
            assessments = [phase for phase in PHASES if trace['scores'][phase]['raw_loss']]
            cells['raw_loss'] += trace['any_raw_loss']
            if trace['any_raw_loss'] or assessments or trace['paid_loss'] or trace['scope_failure']:
                alarm = min((at for at, reason in trace['alarms'] if reason == 'raw_loss'), default=None)
                incidents.append(dict(family=family, law=law, arm=arm, draw=draw, operating=trace['any_raw_loss'],
                                      assessment=' '.join(assessments), raw_loss_alarm=alarm,
                                      paid=trace['paid_loss'], scope=trace['scope_failure']))
            for phase in PHASES:
                score = trace['scores'][phase]
                clock = clocks[key, phase]
                route = active_route(row, trace, events, phase)
                stage = freshness.stages(row, trace, floor, phase)
                clock[route] += 1
                clock[route, 'gain'] += score['gain']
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
        labels = dict(family=family, law=law, arm=arm, draws=total)
        if (total != int(cell['draws']) or record['raw_loss'] != int(cell['operating_raw_histories'])
                or record['group_admissions'] != int(cell['group_approved_by_final'])
                or record['group_nominations'] != int(cell['postedit_group_nominated'])):
            raise ValueError('the stage counts must reproduce the registered report')
        stages.append(dict(labels, **{name:value for name,value in record.items() if name != 'draws'}))
        for phase in PHASES:
            clock = clocks[key, phase]
            active = total - clock['retreat']
            share = clock['operating_share'] / total
            offered = sum(clock[route, 'gain'] for route in ROUTES) / total
            if active != int(cell[f'{phase}_active']) or abs(offered - float(cell[f'{phase}_gain'])) > 1e-12:
                raise ValueError('the attributed gains and routes must match the registered clocks')
            availability.append(dict(labels, phase=phase, gain=offered, active=active, mean_operating_share=share,
                                     availability_gap=1-active/total, allocation_gap=active/total-share,
                                     quality_gap=share-offered,
                                     **{route+'_draws':clock[route] for route in ROUTES},
                                     **{route+'_gain':clock[route,'gain']/total for route in ROUTES},
                                     **{stage+'_gain':clock[stage,'gain']/total for stage in freshness.STAGES if stage != 'fallback'}))
    return stages, availability, incidents


if __name__ == '__main__':
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument('--verified-report', type=Path, required=True)
    cli.add_argument('--output', type=Path, required=True)
    args = cli.parse_args()
    official = {(r['family'], r['law'], r['arm']): r for r in read_csv(args.verified_report/'report'/'cells.csv')
                if r['family'] != design.REFUSAL}
    args.output.mkdir(parents=True, exist_ok=True)
    summary = attribution(freshness.verified_rows(design, args.verified_report), official)
    for name, rows in zip(('stages', 'availability', 'incidents'), summary, strict=True):
        write_csv(args.output/f'{name}.csv', rows)
