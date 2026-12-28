"""Measure when completed pressure checks reach the active water-hammer repair."""

import argparse
from collections import Counter, defaultdict
from concurrent.futures import ProcessPoolExecutor
import json
from pathlib import Path

from confirmatory.study import read_csv, write_csv
from wide_transfer import approval_freshness_attribution as freshness
from wide_transfer import live_event_order_external as design
from wide_transfer.live_event_order_external_tasks import WAVE
from wide_transfer.panel import REGIMES
from wide_transfer.verify_live_event_order_external_report import replay


def summarize(verified):
    totals = defaultdict(Counter)
    samples = {}
    arm = design.study.PRIMARY
    floor = design.FAMILIES[WAVE].baseline
    for row in freshness.verified_rows(design, verified):
        if row['family'] != WAVE:
            continue
        trace, law = row['arms'][arm], row['law']
        law_counts = totals[law]
        law_counts['draws'] += 1
        if not trace['scores']['final']['active']:
            continue
        cutoff, change = row['clocks']['final'], row['switch']
        latest = max((trial for trial in trace['trials'] if trial['approval'] and trial['finish'] <= cutoff),
                     key=lambda trial: trial['finish'])
        start, finish = latest['start'], latest['finish']
        law_counts['active_at_cutoff'] += 1
        law_counts['fresh_repair'] += start >= change
        law_counts['motion_route'] += latest['route'] == 'motion'
        law_counts['repair_challenge'] += latest['repair_challenges'] > 0
        law_counts['pre_repair_alarm'] += any(change <= at <= start for at, _ in trace['alarms'])
        before = [check for check in trace['sequence_renewals'] if finish <= check[0] <= check[1] <= cutoff and check[-1]]
        law_counts['pressure_checked_before_cutoff'] += bool(before)
        law_counts['combined_checked_before_cutoff'] += any(check[2] == 'combined' for check in before)
        later = min((alarm for alarm in trace['alarms'] if alarm[0] > cutoff), default=None)
        same_release = later and not any(trial['approval'] and cutoff < trial['finish'] <= later[0]
                                         for trial in trace['trials'])
        pressure_alarm = bool(same_release and later[1] == 'command_pair_pressure_loss')
        law_counts['first_late_alarm_pressure'] += pressure_alarm
        if pressure_alarm:
            checks = [check for check in trace['sequence_renewals'] if cutoff < check[1] == later[0] and check[-1]]
            if len(checks) != 1 or checks[0][4] >= floor:
                raise ValueError('a pressure-loss alarm needs its verified failed check')
            charge = later[0] - cutoff
            key = law, checks[0][2]
            law_counts['late_pressure_delay_total'] += charge
            law_counts['late_pressure_delay_max'] = max(law_counts['late_pressure_delay_max'], charge)
            law_counts['late_pressure_delay_min'] = min(law_counts.get('late_pressure_delay_min', charge), charge)
            law_counts[f'late_{checks[0][2]}_pressure_alarm'] += 1
            samples.setdefault(key, row)
    archived = {(row['law']): row for row in read_csv(verified/'report'/'cells.csv')
                if row['family'] == WAVE and row['arm'] == arm}
    if set(totals) != set(archived) or any(
        counter['draws'] != int(archived[law]['draws']) or counter['active_at_cutoff'] != int(archived[law]['final_active'])
        for law, counter in totals.items()
    ):
        raise ValueError('the withdrawal attribution must reproduce the complete registered active counts')
    rows = []
    for law, counts in sorted(totals.items()):
        losses = counts['first_late_alarm_pressure']
        rows.append(dict(family=WAVE, law=law, adverse_active_upper=float(archived[law]['adverse_active_upper'])
                         if law not in REGIMES else None,
                         late_pressure_delay_mean=counts['late_pressure_delay_total']/losses if losses else None,
                         **counts))
    return rows, samples


def exact_replay(cohort):
    (law, mode), row = cohort
    line = (json.dumps(row, sort_keys=True, separators=(',', ':'), allow_nan=False) + '\n').encode()
    result, = replay(((f'{law}:{mode}',), line))
    if not result['byte_exact']:
        raise ValueError('the late pressure history must independently reproduce byte for byte')
    return result


if __name__ == '__main__':
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument('--verified-report', type=Path, required=True)
    cli.add_argument('--output', type=Path, required=True)
    cli.add_argument('--workers', type=int, default=4)
    args = cli.parse_args()
    summary, samples = summarize(args.verified_report)
    args.output.mkdir(parents=True, exist_ok=True)
    write_csv(args.output/'pressure-timing.csv', summary)
    with ProcessPoolExecutor(max_workers=args.workers) as pool:
        write_csv(args.output/'pressure-timing-replays.csv', list(pool.map(exact_replay, sorted(samples.items()))))
