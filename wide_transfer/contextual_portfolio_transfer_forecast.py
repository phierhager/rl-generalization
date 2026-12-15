"""Forecast structural and sampling limits without reading the scientific outcomes."""

import argparse
from collections import defaultdict
from itertools import combinations, product
from pathlib import Path

from confirmatory.study import write_csv
from wide_transfer import commitment_slot_return_density as replay
from wide_transfer import contextual_portfolio_transfer_external_tasks as tasks


PASSIVE = 12
FIELDS = ('priority', 'left', 'right', 'obstruction')


def flow_projection(fields, alternate):
    totals = defaultdict(lambda: [0.] * 3)
    for priority, left, right, blocked in product(range(2), repeat=len(FIELDS)):
        values = priority, left, right, blocked
        key = tuple(values[field] for field in fields)
        costs = tasks.CrossedFlow.costs((left, right, blocked), priority, alternate)
        low, high = min(costs), max(costs)
        for choice, cost in enumerate(costs):
            totals[key][choice] += (1. - .78 * (cost - low) / max(1, high - low)) / (2 ** len(FIELDS))
    return sum(max(values) for values in totals.values())


def forecast():
    for family, law in product((tasks.NATIVE, tasks.CAPSTAN), ('stationary', 'dynamics', 'objective')):
        shared_clocks = float((2 * 3 ** len(tasks.TrailSnake.offers)) ** (1 - PASSIVE)) if family == tasks.NATIVE else 1.
        for row in replay.describe(family, tasks.TASKS[family], law):
            if row['fit_trials'] != 48:
                continue
            yield dict(row, shared_clock_probability=shared_clocks, ordered_event_support=1.,
                       fresh_fit_at_full_operation=.95 * row['expected_gain'])
    for law in ('stationary', 'objective'):
        for count in range(len(FIELDS) + 1):
            for included in combinations(range(len(FIELDS)), count):
                ideal = flow_projection(included, law == 'objective')
                yield dict(family=tasks.SENSORS, law=law, fields=tuple(FIELDS[field] for field in included),
                           ideal_context_gain=ideal, ideal_context_at_full_operation=.95 * ideal,
                           ordered_event_support=0.)
    # Exactly one in four public cutting contracts has at most eight requests.
    yield dict(family=tasks.CUTTING, law='stationary', ordered_event_support_upper=.25 ** PASSIVE,
               shared_clock_probability_upper=.25 ** PASSIVE)


if __name__ == '__main__':
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument('--output', type=Path, required=True)
    write_csv(cli.parse_args().output, list(forecast()))
