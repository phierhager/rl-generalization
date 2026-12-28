"""Reuse recent service returns to detect the loss of a policy's useful gain."""

import argparse
from concurrent.futures import ProcessPoolExecutor
from functools import partial
from itertools import product
from pathlib import Path
from unittest.mock import patch

from confirmatory.study import write_csv
from wide_transfer import recurrent_option_online as runner
from wide_transfer import recurrent_option_online_development as development
from wide_transfer import recurrent_option_panel as disclosed
from wide_transfer.recurrent_renewal_screen_development import early_renewal, original_approval


ZERO_GAIN_WINDOW = 16
DRAWS = range(1842390, 1842402)
OriginalWatch = runner.Watch


class ServiceGainWatch:
    def __init__(self, floor, anchor):
        self.floor = floor
        self.run = 0
        self.original = OriginalWatch(anchor)

    def add(self, payout):
        self.run = self.run + 1 if payout <= self.floor else 0
        return self.original.add(payout) or self.run >= ZERO_GAIN_WINDOW


def case(identity):
    family, law, _ = identity
    floor = disclosed.enforced_floor(family, law)
    methods = (('original', OriginalWatch, original_approval),
               ('early_renewal_screen', OriginalWatch, early_renewal),
               ('service_gain_watch', partial(ServiceGainWatch, floor), original_approval))
    rows = []
    for arm, watch, verify in methods:
        with patch.object(runner, 'Watch', watch), patch.object(runner, 'approval', verify):
            result = development.case(identity, verify=verify, late_renewal=True, overlap=True,
                                      compare_lower_bounds=False, panel=disclosed)
        rows.extend(dict(arm=arm, **row) for row in result)
    return rows


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output', required=True, type=Path)
    parser.add_argument('--workers', default=4, type=int)
    args = parser.parse_args()
    work = [(family, law, draw) for family, spec in disclosed.FAMILIES.items() if spec.qualified
            for law, draw in product(disclosed.regimes(family), DRAWS)]
    with ProcessPoolExecutor(max_workers=args.workers) as pool:
        records = [row for case_rows in pool.map(case, work, chunksize=3) for row in case_rows]
    write_csv(args.output, records)
