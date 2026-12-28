"""Use public transition alarms to request an independent pressure check."""

import argparse
from concurrent.futures import ProcessPoolExecutor
from functools import partial
from itertools import product
from pathlib import Path
from random import Random
from unittest.mock import patch

from confirmatory.study import write_csv
from wide_transfer.monitored_composition_transfer import TOTAL
from wide_transfer import live_numeric_transition_response_development as response


CONTROL, SCHEDULED, PRESSURE = response.CONTROL, 'live_numeric_scheduled_pressure_check', 'live_numeric_transition_pressure_check'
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


def schedule_review(renewal):
    rng = Random(f'{renewal.seed}:planned-numeric-pressure:{renewal.leases}')
    auxiliary_budget = (len(renewal.capability.catalogue.names)-1) * (renewal.world.interface.horizon+1)
    earliest, latest = renewal.world.spent + 1, TOTAL - auxiliary_budget
    return rng.randint(earliest, latest) if earliest <= latest and rng.random() < .10 else TOTAL + 1


def collect(panel, identity, namespace, schedule=None):
    alarms, records = [], []
    resolve = partial(pressure_review, records=records)
    with patch.object(response.spacing, 'monitor', partial(response.monitor, recorded=alarms, resolve=resolve,
                                                          schedule=schedule)):
        header, trace = response.learner.collect(panel, identity, response.learner.FACTORED, namespace)
    if not trace.get('refused'):
        trace.update(numeric_transition_alarms=tuple(alarms), triggered_pressure=tuple(records))
    return header, trace


def paired(panel, identity, namespace=NAMESPACE, *, add_scheduled=False):
    header, control = response.learner.collect(panel, identity, response.learner.FACTORED, namespace)
    arms = {CONTROL: control}
    variants = ((SCHEDULED, schedule_review), (PRESSURE, None)) if add_scheduled else ((PRESSURE, None),)
    for arm, schedule in variants:
        matched, arms[arm] = collect(panel, identity, namespace, schedule)
        if header != matched:
            raise ValueError('compare matched edit and assessment clocks')
    return dict(header, arms=arms)


def evaluate(identity, *, scheduled=False):
    panel = response.diagnostic.disclosed.disclosed
    result = paired(panel, identity, add_scheduled=scheduled)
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
                   early_probe_veto=sum(item['cause'] == 'command_pair_pressure_loss' and item['finish'] <= switch + 4096
                                        for item in relevant),
                   first_alarm=alarm, early_alarm=alarm is not None and alarm <= result['clocks']['early'],
                   cumulative=trace['cumulative_gain'], exposed=trace['exposed'])
    return rows


if __name__ == '__main__':
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument('--output', type=Path, required=True)
    cli.add_argument('--workers', type=int, default=4)
    cli.add_argument('--smoke', action='store_true')
    cli.add_argument('--scheduled', action='store_true')
    args = cli.parse_args()
    conditions = product(response.diagnostic.FAMILIES, response.diagnostic.LAWS, DRAWS[:1] if args.smoke else DRAWS)
    measure = partial(evaluate, scheduled=args.scheduled)
    with ProcessPoolExecutor(max_workers=args.workers) as pool:
        write_csv(args.output, [row for records in pool.map(measure, conditions) for row in records])
