"""Separate public timing coverage from high-return program density before assessment."""

import argparse
from collections import Counter
from itertools import product
from pathlib import Path

from confirmatory.study import write_csv
from wide_transfer import commitment_slot_return_density as density
from wide_transfer import commitment_slot_transfer_external_tasks as tasks
from wide_transfer.public_commitment_slot_development import pulse_slots


PASSIVE = 12
FIXED_OFFERS = tasks.NATIVE, tasks.CRAWLER


def service_timing():
    histogram = Counter()
    for start, widths, gaps in product(range(4, 7), product(range(21, 25), repeat=4), product(range(1, 4), repeat=3)):
        words = [0] * tasks.CensoredService.horizon
        age = start
        for index, width in enumerate(widths):
            words[age], words[age+width-1] = 2, 19
            if index < len(gaps):
                age += width+gaps[index]
        histogram[pulse_slots(words)] += 1
    return histogram


def timing(family):
    if family in FIXED_OFFERS:
        return 1, 1., 1.
    if family == tasks.BRACING:
        distinct = 3 ** len(tasks.ElasticBracing.offers)
        return distinct, 1., float(distinct ** (1-PASSIVE))
    histogram = service_timing()
    total = histogram.total()
    eligible = {frames: count for frames, count in histogram.items() if 3 <= len(frames) <= 8}
    return len(histogram), sum(eligible.values()) / total, sum((count/total)**PASSIVE for count in eligible.values())


def report():
    for family in tasks.NOMINATIONS:
        types, usable, shared = timing(family)
        task = tasks.TASKS[family]
        predicted = (list(density.describe(family, task, law)) for law in ('stationary','dynamics','objective'))
        if family == tasks.CENSORED:
            yield dict(family=family, passive_signatures=types, single_reset_eligible=usable, common_timing=shared)
        else:
            for group in predicted:
                for row in group:
                    if row['fit_trials'] in (24,48):
                        yield dict(row, passive_signatures=types, single_reset_eligible=usable, common_timing=shared)


if __name__ == '__main__':
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument('--output', type=Path, required=True)
    args = cli.parse_args()
    write_csv(args.output, list(report()))
