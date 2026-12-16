"""Compare two fixed commitment budgets in the protected live reply fallback."""

import argparse
from concurrent.futures import ProcessPoolExecutor
from itertools import product
from pathlib import Path
from unittest.mock import patch

from confirmatory.study import write_csv
from wide_transfer import reply_pattern_live_development as live


NAMESPACE = 'disclosed-live-joint-reply-fit-budget'
BUDGETS = 32, 48


def compare(identity):
    panel = live.patterns.PANELS.get(identity[0], live.patterns.concurrent)
    rows = []
    for number in BUDGETS:
        with patch.multiple(live.patterns, FIT=number), patch.object(live, 'NAMESPACE', NAMESPACE):
            outcome = live.evaluate(panel, identity, live.ARMS[1])
        rows.append(dict(outcome, arm=f'{number}_commitment_resets', fit_budget=number))
    return rows


if __name__ == '__main__':
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument('--first-draw', type=int, required=True)
    cli.add_argument('--draws', type=int, default=8)
    cli.add_argument('--output', type=Path, required=True)
    args = cli.parse_args()
    panels = (*live.patterns.PANELS.items(), (live.patterns.concurrent.REFUSAL, live.patterns.concurrent))
    cases = ((family, law, draw) for family, panel in panels for law, draw in
             product(panel.regimes(family), range(args.first_draw, args.first_draw + args.draws)))
    with ProcessPoolExecutor(max_workers=4) as pool:
        write_csv(args.output, [row for group in pool.map(compare, cases) for row in group])
