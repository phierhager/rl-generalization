"""Test broad initial candidate coverage under a blind edit and a fixed service rule."""

import argparse
from concurrent.futures import ProcessPoolExecutor
from itertools import product
from pathlib import Path

from confirmatory.study import write_csv
from wide_transfer.recurrent_global_screen_development import ARMS, PANELS, surveyed_proposal
from wide_transfer.recurrent_option_learning import propose
from wide_transfer.recurrent_residual_online_development import compare


NAMESPACE = 'disclosed-recurrent-global-screen-online'
DRAWS = range(1842920, 1842928)


def case(task):
    methods = [(arm, dict(propose=build)) for arm, build in zip(ARMS, (propose, surveyed_proposal), strict=True)]
    return list(compare(task, methods, NAMESPACE, metered=True, panels=PANELS))


def report(output, workers):
    tasks = [(index, family, law, draw) for index, panel in enumerate(PANELS)
             for family, spec in panel.FAMILIES.items() if spec.qualified
             for law, draw in product(panel.regimes(family), DRAWS)]
    with ProcessPoolExecutor(max_workers=workers) as pool:
        rows = [row for batch in pool.map(case, tasks, chunksize=2) for row in batch]
    write_csv(output, rows)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output', type=Path, required=True)
    parser.add_argument('--workers', type=int, default=3)
    report(**vars(parser.parse_args()))
