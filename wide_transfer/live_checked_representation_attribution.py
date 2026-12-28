"""Attribute verified gains to the acquisition and admission stages of the checked routes."""

import argparse
from collections import Counter, defaultdict
from pathlib import Path

from confirmatory.study import read_csv, write_csv
from wide_transfer import approval_freshness_attribution as freshness
from wide_transfer import live_checked_representation_external as design


study = design.study
PHASES = study.PHASES
ROUTES = 'retreat', 'ordinary', *study.ROUTES
FIT_SIGNALS = ('block_checked', 'promoted_recoded', 'chart_verified', 'numeric_screen')


def active_route(trace, clock, active, nominations):
    if not active:
        return 'retreat'
    admission = max((trial for trial in trace['trials'] if trial['approval'] and trial['finish'] <= clock),
                    key=lambda trial: trial['finish'])
    selected = [route for route, starts in nominations.items() if admission['start'] in starts]
    if len(selected) > 1:
        raise ValueError('one approved controller cannot use both new representation routes')
    return selected[0] if selected else 'ordinary'


def stages(row, arm, totals, phase_totals):
    trace = row['arms'][arm]
    switch = row['switch']
    events = trace['binding_events']
    earlier = [event for event in events if event['start'] < switch]
    current = [event for event in events if event['start'] >= switch]
    totals['draws'] += 1
    totals['preedit_fit_histories'] += bool(earlier)
    totals['preedit_positive_fit_histories'] += any(event.get('fit_positive') for event in earlier)
    totals['preedit_positive_resets'] += sum(event.get('fit_positive', 0) for event in earlier)
    totals['preedit_screen_accepts'] += any(event.get('accepted') for event in earlier)
    totals['preedit_approvals'] += any(trial['approval'] and trial['finish'] < switch for trial in trace['trials'])
    totals['postedit_fit_histories'] += bool(current)
    totals['postedit_fits'] += len(current)
    totals['postedit_positive_fit_histories'] += any(event.get('fit_positive') for event in current)
    for signal in FIT_SIGNALS:
        totals[f'{signal}_histories'] += any(event.get(signal) for event in current)
    totals['program_query_resets'] += sum(event.get('shared_program_resets', 0) for event in current)
    totals['program_shortlist_resets'] += sum(event.get('shortlist_program_resets', 0) for event in current)

    all_nominations = {}
    for route, (fitted, nominated) in study.ROUTES.items():
        all_nominations[route] = {event['start'] for event in events if event.get(nominated)}
        fresh = {start for start in all_nominations[route] if start >= switch}
        totals[f'{route}_fit_histories'] += any(event.get(fitted) for event in current)
        totals[f'{route}_nominated'] += bool(fresh)
        approved = [trial['finish'] for trial in trace['trials'] if trial['start'] in fresh and trial['approval']
                    and trial['repair_challenges']]
        for phase in PHASES:
            totals[f'{route}_approved_{phase}'] += any(finish <= row['clocks'][phase] for finish in approved)

    control = row['arms'][study.CONTROL]
    for phase in PHASES:
        score = trace['scores'][phase]
        route = active_route(trace, row['clocks'][phase], score['active'], all_nominations)
        phase_totals[phase][route, 'draws'] += 1
        phase_totals[phase][route, 'gain'] += score['gain']
        phase_totals[phase][route, 'lift'] += score['gain'] - control['scores'][phase]['gain']
        phase_totals[phase]['share'] += score['share']


def summarize(rows, official):
    totals = defaultdict(Counter)
    phase_totals = defaultdict(lambda: {phase: Counter() for phase in PHASES})
    for row in rows:
        for arm in study.ARMS:
            key = row['family'], row['law'], arm
            stages(row, arm, totals[key], phase_totals[key])
    if totals.keys() != official.keys():
        raise ValueError('the attributed and reported condition rosters must match')

    stage_rows, clock_rows = [], []
    for (family, law, arm), counts in sorted(totals.items()):
        key = family, law, arm
        cell = official[key]
        draws = counts['draws']
        registered = ('draws', 'postedit_fits', *(f'{route}_{field}' for route in study.ROUTES
                      for field in ('fit_histories', 'nominated', *(f'approved_{phase}' for phase in PHASES))))
        if any(counts[field] != int(cell[field]) for field in registered):
            raise ValueError(f'acquisition counts differ from the signed report for {key}')
        identity = dict(family=family, law=law, arm=arm)
        stage_rows.append(dict(identity, **counts))
        for phase, clock in phase_totals[key].items():
            count = {route: clock[route, 'draws'] for route in ROUTES}
            gain = {route: clock[route, 'gain']/draws for route in ROUTES}
            lift = {route: clock[route, 'lift']/draws for route in ROUTES}
            active, offered = draws-count['retreat'], sum(gain.values())
            other = float(official[family, law, study.CONTROL][f'{phase}_gain'])
            if (sum(count.values()) != draws or active != int(cell[f'{phase}_active'])
                    or abs(offered - float(cell[f'{phase}_gain'])) > 1e-12
                    or abs(sum(lift.values()) - (offered - other)) > 1e-12):
                raise ValueError(f'route contributions differ from the signed report for {key}, {phase}')
            clock_rows.append(dict(identity, phase=phase, draws=draws, active=active,
                                   gain=offered, lift=sum(lift.values()), share=clock['share']/draws,
                                   **{f'{route}_draws': count[route] for route in ROUTES},
                                   **{f'{route}_gain': gain[route] for route in ROUTES},
                                   **{f'{route}_lift': lift[route] for route in ROUTES}))
    return stage_rows, clock_rows


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--verified-report', type=Path, required=True)
    args = parser.parse_args()
    official = {(r['family'], r['law'], r['arm']): r
                for r in read_csv(args.verified_report / 'report/cells.csv') if r['family'] != design.REFUSAL}
    stage_rows, clock_rows = summarize(freshness.verified_rows(design, args.verified_report), official)
    write_csv(args.verified_report / 'scientific-stages.csv', stage_rows)
    write_csv(args.verified_report / 'route-attribution.csv', clock_rows)
