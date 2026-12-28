"""Test additional fitting when a global option is below the desired gain."""

import argparse
from concurrent.futures import ProcessPoolExecutor
from itertools import product
from pathlib import Path
from unittest.mock import patch

from confirmatory.study import write_csv
from wide_transfer import recurrent_option_development as pure
from wide_transfer import recurrent_option_learning as learner
from wide_transfer import recurrent_option_online_development as online
from wide_transfer.guarded_transfer import OPERATIONAL


TARGETS = (('original', learner.GLOBAL_TARGET), ('oracle_target', .80 / OPERATIONAL))
PURE_DRAWS = range(1842210, 1842222)
ONLINE_DRAWS = range(1842230, 1842238)


def case(settings):
    mode, identity = settings
    rows = []
    for name, target in TARGETS:
        with patch.object(learner, 'GLOBAL_TARGET', target):
            if mode == 'online':
                outcomes = online.case(identity, late_renewal=True, overlap=True, compare_lower_bounds=False)
            else:
                outcomes = [pure.case(identity, fit_limit=18_000)]
        rows.extend(dict(target=name, screen_target=target, **row) for row in outcomes)
    return rows


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output', required=True, type=Path)
    parser.add_argument('--mode', required=True, choices=('pure', 'online'))
    parser.add_argument('--workers', type=int, default=4)
    args = parser.parse_args()
    draws = PURE_DRAWS if args.mode == 'pure' else ONLINE_DRAWS
    cohort = [(args.mode, (family, law, draw))
              for family, spec in pure.design.FAMILIES.items() if spec.qualified
              for law, draw in product(pure.design.regimes(family), draws)]
    with ProcessPoolExecutor(max_workers=args.workers) as pool:
        rows = [row for pair in pool.map(case, cohort, chunksize=4) for row in pair]
    write_csv(args.output, rows)
