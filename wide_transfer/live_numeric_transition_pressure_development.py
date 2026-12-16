"""Use public transition alarms to request an independent pressure check."""

import argparse
from concurrent.futures import ProcessPoolExecutor
from functools import partial
from itertools import product
from pathlib import Path
from unittest.mock import patch

from confirmatory.study import write_csv
from wide_transfer import live_numeric_transition_response_development as response


CONTROL, PRESSURE = response.CONTROL, 'live_numeric_transition_pressure_check'
NAMESPACE = 'engineering-live-numeric-transition-pressure'
DRAWS = range(2306300, 2306316)
settings = response.spacing.spacing.pressure.circuit_settings


def pressure_review(renewal, records):
    start = renewal.world.spent
    if renewal.active is None or renewal.active[1] is not renewal.numerical_policy:
        return None
    through = renewal.through
    count = len(renewal.capability.catalogue.names) - 1
    seed = f'{renewal.seed}:early-transition-pressure:{renewal.leases}'
    first = len(renewal.records)
    try:
        with patch.multiple(settings, RENEWAL_PERIOD=0, RENEWAL_CHECKS=count):
            cause, checked = renewal.test_circuit(0, seed)
    finally:
        renewal.through = through
    receipts = tuple(renewal.records[first:])
    if sum(item[5] for item in receipts) != renewal.world.spent - start or (checked and not receipts):
        raise ValueError('each triggered pressure reset must charge its authenticated duration')
    records.append(dict(start=start, finish=renewal.world.spent, cause=cause, receipts=receipts))
    return cause


def paired(panel, identity, namespace=NAMESPACE):
    header, control = response.learner.collect(panel, identity, response.learner.FACTORED, namespace)
    alarms, records = [], []
    resolve = partial(pressure_review, records=records)
    with patch.object(response.spacing, 'monitor', partial(response.monitor, recorded=alarms, resolve=resolve)):
        matched, pressure = response.learner.collect(panel, identity, response.learner.FACTORED, namespace)
    if header != matched:
        raise ValueError('compare matched edit and assessment clocks')
    if not pressure.get('refused'):
        pressure.update(numeric_transition_alarms=tuple(alarms), triggered_pressure=tuple(records))
    return dict(header, arms={CONTROL: control, PRESSURE: pressure})


def evaluate(identity):
    panel = response.diagnostic.disclosed.disclosed
    result = paired(panel, identity)
    rows = response.learner.service.trace_receipts(result)
    for row in rows:
        trace = result['arms'][row['arm']]
        if row['refused']:
            continue
        alarms = trace.get('numeric_transition_alarms', ())
        review = trace.get('triggered_pressure', ())
        switch = result['switch']
        relevant = [r for r in review if r['start'] >= switch]
        alarm = min((time for time, _ in trace['alarms'] if time >= switch), default=None)
        row.update(transition_alarms=len(alarms), before=sum(value < switch for value in alarms), reviews=len(review),
                   checks=sum(len(item['receipts']) for item in review), cost=sum(item['finish'] - item['start'] for item in review),
                   fresh_reviews=len(relevant), raw_probe=sum(item['cause'] == 'command_pair_pressure_loss' for item in review),
                   first_alarm=alarm, early_alarm=alarm is not None and alarm <= result['clocks']['early'],
                   cumulative=trace['cumulative_gain'], exposed=trace['exposed'])
    return rows


if __name__ == '__main__':
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument('--output', type=Path, required=True)
    cli.add_argument('--workers', type=int, default=4)
    cli.add_argument('--smoke', action='store_true')
    args = cli.parse_args()
    conditions = product(response.diagnostic.FAMILIES, response.diagnostic.LAWS, DRAWS[:1] if args.smoke else DRAWS)
    with ProcessPoolExecutor(max_workers=args.workers) as pool:
        write_csv(args.output, [row for records in pool.map(evaluate, conditions) for row in records])
