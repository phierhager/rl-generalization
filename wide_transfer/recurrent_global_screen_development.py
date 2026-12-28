"""Test whether every global candidate should receive a short ordinary screen."""

import argparse
from concurrent.futures import ProcessPoolExecutor
from itertools import product
from pathlib import Path

from confirmatory.study import write_csv
from wide_transfer import recurrent_option_panel, recurrent_service_panel
from wide_transfer.recurrent_global_screen import surveyed_proposal
from wide_transfer.recurrent_option_development import case as assess
from wide_transfer.recurrent_option_learning import propose


DRAWS = range(1842900, 1842908)
FIT_BUDGET = 18_000
PANELS = (recurrent_option_panel, recurrent_service_panel)
ARMS = ('fixed_order', 'survey_then_check')


def case(task):
    panel, *identity = task
    builders = (propose, surveyed_proposal)
    return [dict(arm=arm, **assess(identity, build=builder, fit_limit=FIT_BUDGET, panel=PANELS[panel]))
            for arm, builder in zip(ARMS, builders, strict=True)]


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
