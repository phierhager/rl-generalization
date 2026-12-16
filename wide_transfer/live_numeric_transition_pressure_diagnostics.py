"""Attribute signed pressure reviews, withdrawals and fresh approvals by time."""

import argparse
from collections import Counter, defaultdict
from pathlib import Path
from statistics import mean

from confirmatory.study import write_csv
from wide_transfer import approval_freshness_attribution as signed
from wide_transfer import live_numeric_transition_pressure_external as design


def phases(row, trace):
    change = row['switch']
    approved = [trial for trial in trace['trials'] if trial['approval']]
    numeric_starts = {event['start'] for event in trace['binding_events'] if event.get('numeric_nomination')}
    return {
        phase: dict(active=score['active'], gain=score['gain'],
                    active_numeric=score['active'] and max(
                        (trial for trial in approved if trial['finish'] <= clock), key=lambda trial: trial['finish']
                    )['start'] in numeric_starts,
                    current_approved=any(change <= trial['start'] <= trial['finish'] <= clock for trial in approved),
                    current_checked=any(change <= trial['start'] <= trial['finish'] <= clock
                                        and trial['repair_challenges'] for trial in approved))
        for phase, clock in row['clocks'].items() for score in (trace['scores'][phase],)
    }


def analyze(rows):
    cells, clocks, incidents = defaultdict(list), defaultdict(list), []
    for row in rows:
        change = row['switch']
        baseline = row['arms'][design.study.CONTROL]
        baseline_alarm = [time for time, reason in baseline.get('alarms', ()) if reason == 'raw_loss']
        for arm, trace in row['arms'].items():
            if trace.get('refused'):
                continue
            reviews = trace.get('triggered_pressure', ())
            finished = [review for review in reviews if review['receipts']]
            post = [review for review in finished if review['start'] >= change]
            detected = [review for review in post if review['cause'] == 'command_pair_pressure_loss']
            early = [review for review in detected if review['finish'] <= change + design.study.DETECTION_CLOCK]
            loss = [time for time, reason in trace['alarms'] if reason == 'raw_loss']
            first = min((time for time, _ in trace['alarms'] if time >= change), default=None)
            key = row['family'], row['law'], arm
            cells[key].append(Counter(reviewed=bool(finished), postedit_review=bool(post), postedit_veto=bool(detected),
                                      early_veto=bool(early), paid_loss=trace['paid_loss'], any_raw=trace['any_raw_loss'],
                                      timely_retirement=first is not None and first - change <= design.study.DETECTION_CLOCK
                                      and not trace['any_raw_loss'], charged=sum(x['finish'] - x['start'] for x in finished),
                                      reviews=len(finished), exposed=trace['exposed'],
                                      raw_checks=sum(len(x['receipts']) for x in finished),
                                      alarmed_before_edit=any(at < change for at in trace.get('numeric_transition_alarms', ()))))
            for clock, stats in phases(row, trace).items():
                clocks[(*key, clock)].append(stats)
            if loss or detected or baseline_alarm:
                prior_pressure = sum(change <= start <= finish and (not loss or finish < loss[0])
                                     for start, finish, *_ in trace['sequence_renewals'])
                incidents.append(dict(family=row['family'], law=row['law'], draw=row['draw'], arm=arm, switch=change,
                                      original_raw_alarm=min(baseline_alarm, default=None),
                                      new_raw_alarm=min(loss, default=None), first_withdrawal=first,
                                      original_operating_loss=baseline['any_raw_loss'], operating_loss=trace['any_raw_loss'],
                                      early_review_veto=min((event['finish'] for event in early), default=None),
                                      postedit_review_veto=min((event['finish'] for event in detected), default=None),
                                      postedit_completed_pressure=prior_pressure, paid_loss=trace['paid_loss'],
                                      scope_failure=trace['scope_failure']))
    summary = [dict(family=family, law=law, arm=arm, draws=len(items),
                    **{key: sum(item[key] for item in items) for key in items[0]})
               for (family, law, arm), items in sorted(cells.items())]
    stages = [dict(family=family, law=law, arm=arm, clock=phase, draws=len(items),
                   **{key: mean(item[key] for item in items) if key == 'gain' else sum(item[key] for item in items)
                      for key in items[0]})
              for (family, law, arm, phase), items in sorted(clocks.items())]
    return summary, stages, incidents


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--verified-report', type=Path, required=True)
    parser.add_argument('--output', type=Path, required=True)
    args = parser.parse_args()
    args.output.mkdir(parents=True, exist_ok=True)
    for name, records in zip(('pressure-attribution', 'repair-clocks', 'pressure-incidents'),
                             analyze(signed.verified_rows(design, args.verified_report)), strict=True):
        write_csv(args.output / f'{name}.csv', records)
