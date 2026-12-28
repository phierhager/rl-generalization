"""Compare targeted pressure reviews with an independent clock from a disclosed matched history."""

import argparse
from collections import defaultdict
from concurrent.futures import ProcessPoolExecutor
from functools import partial
from itertools import product
from pathlib import Path
from random import Random

from confirmatory.study import write_csv
from wide_transfer import approval_freshness_attribution as verified
from wide_transfer import live_numeric_transition_pressure_development as review
from wide_transfer import live_numeric_transition_pressure_external as disclosed
from wide_transfer import live_numeric_transition_pressure_runner as study
from wide_transfer.live_numeric_transition_pressure_external_tasks import CARRIER, SHUNT


YOKED = 'independent_disclosed_review_clock'
NAMESPACE = 'engineering-yoked-transition-pressure'
DRAWS = range(2309700, 2309732)
CASES = tuple(product((CARRIER, SHUNT), ('stationary', 'dynamics', 'aliased', 'misdirected')))


def donor_tape(trace):
    approvals = sorted(trial['finish'] for trial in trace['trials'] if trial['approval'])
    offsets = {}
    for event in trace.get('triggered_pressure', ()):
        if not event['receipts']:
            continue
        lease = sum(time <= event['start'] for time in approvals)
        if lease == 0 or lease in offsets:
            raise ValueError('each completed extra review must follow one eligible approval')
        offsets[lease] = event['start'] - approvals[lease - 1]
    return offsets


def donated_schedules(path):
    groups = defaultdict(list)
    for row in verified.verified_rows(disclosed, path):
        key = row['family'], row['law']
        if key in CASES:
            groups[key].append((row['draw'], donor_tape(row['arms'][study.PRIMARY])))
    if set(groups) != set(CASES) or any(len(tapes) != len(disclosed.DRAWS) for tapes in groups.values()):
        raise ValueError('use the complete authenticated historical arm for each development cell')
    return groups


def clocks(renewal, offsets):
    offset = offsets.get(renewal.leases)
    return review.TOTAL + 1 if offset is None else renewal.world.spent + offset


def evaluate(identity, histories):
    family, law, draw = identity
    random = Random(f'{NAMESPACE}:donor:{family}:{law}:{draw}')
    donor, offsets = random.choice(histories[family, law])
    received, original = review.response.learner.collect(disclosed, identity, study.CONTROL, NAMESPACE)
    triggered_header, triggered = review.collect(disclosed, identity, NAMESPACE)
    yoked_header, yoked = review.collect(disclosed, identity, NAMESPACE, partial(clocks, offsets=offsets))
    if received != triggered_header or received != yoked_header:
        raise ValueError('the review methods must all face matching change and evaluation clocks')
    row = dict(received, arms={study.CONTROL: original, study.PRIMARY: triggered, YOKED: yoked})
    summaries = review.response.learner.service.trace_receipts(row)
    for record in summaries:
        trace = row['arms'][record['arm']]
        resets = [event for event in trace.get('triggered_pressure', ()) if event['receipts']]
        early = [event for event in resets if row['switch'] <= event['start'] <= event['finish']
                 <= row['switch'] + study.DETECTION_CLOCK]
        record.update(donor=donor, donor_reviews=len(offsets), reviews=len(resets), early_reviews=len(early),
                      charge=sum(event['finish'] - event['start'] for event in resets),
                      early_veto=any(event['cause'] == 'command_pair_pressure_loss' for event in early),
                      timely_withdrawal=study.early_clean_loss_detection(row, record['arm']),
                      cumulative=trace['cumulative_gain'])
    return summaries


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--verified-report', type=Path, required=True)
    parser.add_argument('--output', type=Path, required=True)
    parser.add_argument('--workers', type=int, default=4)
    parser.add_argument('--smoke', action='store_true')
    options = parser.parse_args()
    tapes = donated_schedules(options.verified_report)
    roster = ((family, law, draw) for (family, law), draw in product(sorted(CASES), DRAWS[:1] if options.smoke else DRAWS))
    with ProcessPoolExecutor(max_workers=options.workers) as pool:
        write_csv(options.output, [row for result in pool.map(partial(evaluate, histories=tapes), roster) for row in result])
