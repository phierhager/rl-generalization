"""Attribute verified live gains to framing, policy release and renewed pressure."""

import argparse
from collections import Counter, defaultdict
from math import isclose
from pathlib import Path

from confirmatory.study import read_csv, write_csv
from wide_transfer import approval_freshness_attribution as freshness
from wide_transfer import live_frame_memory_external as design
from wide_transfer.live_event_order_stage_attribution import count_fits
from wide_transfer.live_frame_memory_development import framed_starts, live


PHASES = freshness.PHASES


def approval_route(admission, fit):
    if admission['route'] != live.TAG or fit is None or not fit['accepted']:
        return admission['route']
    mode = fit['mode']
    if mode == 'credit' and fit.get('framed_queries'):
        return 'credit_from_framed_queries'
    if mode == 'credit' and fit.get('ordered_queries'):
        return 'credit_from_ordered_queries'
    return mode


def measure(rows):
    totals, clocks, routes, paired = defaultdict(Counter), defaultdict(Counter), defaultdict(Counter), defaultdict(Counter)
    for row in rows:
        family, law, change = row['family'], row['law'], row['switch']
        floor = design.FAMILIES[family].baseline
        baseline, guarded = (row['arms'][arm] for arm in (design.study.GROUPED, design.study.PRIMARY))
        pair = paired[family, law]
        pair['draws'] += 1
        pair['guarded_only_active'] += guarded['scores']['final']['active'] and not baseline['scores']['final']['active']
        pair['memory_only_active'] += baseline['scores']['final']['active'] and not guarded['scores']['final']['active']
        pair['guarded_only_operating_loss'] += guarded['any_raw_loss'] and not baseline['any_raw_loss']
        pair['memory_only_operating_loss'] += baseline['any_raw_loss'] and not guarded['any_raw_loss']
        pair['guarded_only_pressure_decline'] += (any(t['failed_repair_challenge'] for t in guarded['trials'])
                                                 and not any(t['failed_repair_challenge'] for t in baseline['trials']))
        pair['paired_gain_sum'] += guarded['scores']['final']['gain'] - baseline['scores']['final']['gain']
        pair['paired_cumulative_sum'] += guarded['cumulative_gain'] - baseline['cumulative_gain']
        for arm, trace in row['arms'].items():
            key = family, law, arm
            count = totals[key]
            count['draws'] += 1
            fits = {event['start']: event for event in trace['binding_events']}
            before = [event for start, event in fits.items() if start < change]
            after = [event for start, event in fits.items() if start >= change]
            for clock, events in (('preedit', before), ('postedit', after)):
                framed = [event for event in events if event.get('framed')]
                count.update({f'{clock}_{name}': value for name, value in count_fits(events).items()})
                count[f'framed_{clock}_fits'] += len(framed)
                count[f'framed_{clock}_queries'] += sum(event['framed_queries'] for event in framed)
                count[f'framed_{clock}_positive_histories'] += any(event['framed_positive_candidates'] for event in framed)
                count[f'framed_{clock}_consuming_fits'] += sum(event['framed'] == 'consuming' for event in framed)
                count[f'framed_{clock}_joint_fits'] += sum(event['framed'] == 'joint_slots' for event in framed)
            backed = framed_starts(after)
            approvals = [trial for trial in trace['trials'] if trial['approval']]
            count['framed_offered'] += bool(backed)
            count['initial_approval'] += any(trial['finish'] < change for trial in approvals)
            count['postedit_attempt'] += any(trial['start'] >= change for trial in trace['trials'])
            count['pressure_decline_histories'] += any(trial['failed_repair_challenge'] for trial in trace['trials'])
            fresh = [trial for trial in approvals if trial['start'] >= change and trial['finish'] <= row['clocks']['final']]
            count['fresh_approvals'] += bool(fresh)
            count['checked_fresh_approvals'] += any(trial['repair_challenges'] for trial in fresh)
            count['operating_raw_histories'] += trace['any_raw_loss']
            count['assessment_loss_histories'] += any(score['raw_loss'] for score in trace['scores'].values())
            for phase in PHASES:
                score, at = trace['scores'][phase], row['clocks'][phase]
                clock = clocks[key, phase]
                active = score['active']
                clock['draws'] += 1
                clock['active'] += active
                clock['share'] += score['share']
                clock['gain'] += score['gain']
                if phase in ('early', 'final'):
                    count[f'framed_approved_by_{phase}'] += any(t['route'] == live.TAG and t['start'] in backed and t['finish'] <= at
                                                                for t in approvals)
                if active:
                    admission = max((t for t in approvals if t['finish'] <= at), key=lambda t: t['finish'])
                    route = approval_route(admission, fits.get(admission['start']))
                    freshness_stage = freshness.stages(row, trace, floor, phase)
                    entry = routes[key, phase, route, freshness_stage]
                    entry['histories'] += 1
                    entry['gain'] += score['gain']
                    entry['share'] += score['share']
    return totals, clocks, routes, paired


def summarize(verified):
    official = {(row['family'], row['law'], row['arm']): row for row in read_csv(verified/'report'/'cells.csv')
                if row['family'] != design.REFUSAL}
    counts, clocks, routes, paired = measure(freshness.verified_rows(design, verified))
    if set(counts) != set(official):
        raise ValueError('require the complete registered protected panel')
    stages, availability, decomposition, pressure = [], [], [], []
    checks = ('draws', 'framed_preedit_fits', 'framed_postedit_fits', 'framed_postedit_queries', 'framed_offered',
              'framed_approved_by_early', 'framed_approved_by_final', 'fresh_approvals', 'checked_fresh_approvals',
              'pressure_decline_histories', 'operating_raw_histories', 'assessment_loss_histories')
    for key, counter in sorted(counts.items()):
        family, law, arm = key
        cell = official[key]
        if any(counter[name] != int(cell[name]) for name in checks):
            raise ValueError(f'attribution must reproduce the registered cell for {key}')
        labels = dict(family=family, law=law, arm=arm)
        stages.append(dict(labels, **counter))
        for phase in PHASES:
            clock = clocks[key, phase]
            active, draws = clock['active'], clock['draws']
            gain, share = clock['gain']/draws, clock['share']/draws
            if active != int(cell[f'{phase}_active']) or not isclose(gain, float(cell[f'{phase}_gain']), rel_tol=0, abs_tol=1e-12):
                raise ValueError(f'clock attribution must reproduce the registered gain at {key}, {phase}')
            availability.append(dict(labels, phase=phase, active=active, draws=draws, gain=gain, operating_share=share,
                                     oracle_if_all_inactive_repaired=gain+1-active/draws,
                                     admission_gap=1-active/draws, operating_gap=active/draws-share, quality_gap=share-gain))
    for ((family, law, arm), phase, route, stage), counter in sorted(routes.items()):
        draws = counts[family, law, arm]['draws']
        decomposition.append(dict(family=family, law=law, arm=arm, phase=phase, route=route, stage=stage, draws=draws,
                                  histories=counter['histories'], gain_share=counter['gain']/draws,
                                  operating_share=counter['share']/draws))
    for (family, law), counter in sorted(paired.items()):
        draws = counter['draws']
        gain, cumulative = counter.pop('paired_gain_sum'), counter.pop('paired_cumulative_sum')
        pressure.append(dict(family=family, law=law, paired_gain=gain/draws, paired_cumulative=cumulative/draws, **counter))
    return stages, availability, decomposition, pressure


if __name__ == '__main__':
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument('--verified-report', type=Path, required=True)
    cli.add_argument('--output', type=Path, required=True)
    args = cli.parse_args()
    values = summarize(args.verified_report)
    args.output.mkdir(parents=True, exist_ok=True)
    for name, rows in zip(('stages', 'availability', 'gain-routes', 'paired-pressure'), values, strict=True):
        write_csv(args.output/f'{name}.csv', rows)
