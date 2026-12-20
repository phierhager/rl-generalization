"""Spend more identification probes on the most frequent operational interval."""

import argparse
from concurrent.futures import ProcessPoolExecutor
from itertools import product
from pathlib import Path
from unittest.mock import patch

from confirmatory.study import write_csv
from wide_transfer import learned_probe_direction_development as base


REFERENCE = base.GAPS
FOCUSED = 1, 1, 1, 1, 2, 2, 2, 2, 2, 2, 2, 2, 2, 2, 4, 6
RESERVED, DRAWS = 2324559, range(2324560, 2324584)


def compare(identity):
    records = []
    for arm, source in (('distributed', REFERENCE), ('targeted', FOCUSED)):
        with patch.multiple(base, GAPS=source, ARMS=('checked_gaps',)):
            record, = base.measure(identity)
        records.append(dict(record, arm=arm, allocation_gap_1=source.count(1), allocation_gap_2=source.count(2),
                            allocation_gap_4=source.count(4), allocation_gap_6=source.count(6)))
    if any(records[0].get(field) != records[1].get(field) for field in ('scout_charge', 'fit_charge')):
        raise ValueError('targeted probe allocation must retain the matched identification budget')
    return records


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output', type=Path, required=True)
    parser.add_argument('--workers', type=int, default=5)
    parser.add_argument('--smoke', action='store_true')
    args = parser.parse_args()
    if len(REFERENCE) != len(FOCUSED) or set(REFERENCE) != set(FOCUSED):
        raise ValueError('retain the same query count and multiple-testing family')
    draws = (RESERVED,) if args.smoke else DRAWS
    with ProcessPoolExecutor(max_workers=args.workers) as executor:
        write_csv(args.output, [row for pair in executor.map(compare, product(base.CONDITIONS, draws)) for row in pair])
