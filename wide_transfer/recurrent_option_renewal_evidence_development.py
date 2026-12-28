"""Test renewal monitors that require direct evidence of a current gain decline."""

import argparse
from concurrent.futures import ProcessPoolExecutor
from itertools import product
from pathlib import Path

from confirmatory.study import write_csv
from wide_transfer import recurrent_option_online_development as ordinary
from wide_transfer.recurrent_option_online import approval


DRAWS = range(1840520, 1840528)


def case(identity):
    return [dict(row, renewal_alarm=arm)
            for arm, compare_lower in (('two_lower_bounds', True), ('upper_against_prior_lower', False))
            for row in ordinary.case(identity, verify=approval, late_renewal=True, overlap=True,
                                     compare_lower_bounds=compare_lower)]


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output', type=Path, required=True)
    parser.add_argument('--workers', type=int, default=4)
    options = parser.parse_args()
    tasks = [name for name, spec in ordinary.design.FAMILIES.items() if spec.qualified]
    work = product(tasks, ordinary.design.LAWS, DRAWS)
    with ProcessPoolExecutor(max_workers=options.workers) as pool:
        records = [row for group in pool.map(case, work) for row in group]
    write_csv(options.output, records)
