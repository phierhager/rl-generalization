"""Compare paused revalidation with renewal during a certified policy's live lease."""

import argparse
from concurrent.futures import ProcessPoolExecutor
from itertools import product
from pathlib import Path

from confirmatory.study import write_csv
from wide_transfer import recurrent_option_online_development as ordinary
from wide_transfer.recurrent_option_online import approval


DRAWS = range(1840490, 1840496)


def case(identity):
    return [dict(row, renewal_schedule=arm)
            for arm, overlap in (('after_expiry', False), ('while_active', True))
            for row in ordinary.case(identity, verify=approval, late_renewal=True, overlap=overlap)]


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output', type=Path, required=True)
    parser.add_argument('--workers', type=int, default=4)
    args = parser.parse_args()
    families = [family for family, spec in ordinary.design.FAMILIES.items() if spec.qualified]
    work = product(families, ('stationary', 'dynamics', 'aliased', 'misdirected'), DRAWS)
    with ProcessPoolExecutor(max_workers=args.workers) as pool:
        outcomes = [row for group in pool.map(case, work) for row in group]
    write_csv(args.output, outcomes)
