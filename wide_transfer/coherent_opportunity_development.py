"""Compare coherent allocation with a no-eligible-state fallback on disclosed draws."""

import argparse
from concurrent.futures import ProcessPoolExecutor
from itertools import product
from pathlib import Path
from unittest.mock import patch

from confirmatory.study import write_csv
from wide_transfer import checked_coherent_opportunity_service as guarded
from wide_transfer import checked_signal_window_service as summary
from wide_transfer import coherent_event_transfer_external as disclosed
from wide_transfer import verify_coherent_event_transfer as older


TASKS = disclosed.tasks.XIANGQI, disclosed.tasks.RECEIVER, older.development.ALLOCATION, older.development.INVESTMENT
NAMESPACE = 'disclosed-empty-coherent-opportunity'
ARMS = 'ranked_literal', 'ranked_coherent', 'checked_opportunity'


def evaluate(design, identity, arm):
    counts = []
    fit = guarded.learn if arm == ARMS[-1] else guarded.LEARN

    def observe(*args):
        proposal, traces, evidence = fit(*args)
        counts.append(evidence)
        return proposal, traces, evidence

    with patch.object(guarded.prior.development, 'learn', observe):
        result = guarded.prior.evaluate(design, identity, NAMESPACE, coherent=arm != ARMS[0])
    return dict(summary.summarize(identity, arm, result), coherent_queries=len(counts),
                supported_queries=sum(row['eligible'] > 0 for row in counts), proposals=sum(row['nominations'] > 0 for row in counts))


def compare(identity):
    family, law, draw = identity
    design = disclosed if family in disclosed.FAMILIES else older.panel(family)
    return [evaluate(design, identity, arm) for arm in ARMS]


if __name__ == '__main__':
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument('--first-draw', type=int, required=True)
    cli.add_argument('--draws', type=int, default=8)
    cli.add_argument('--output', type=Path, required=True)
    args = cli.parse_args()
    cases = product(TASKS, disclosed.regimes(TASKS[0]), range(args.first_draw, args.first_draw + args.draws))
    with ProcessPoolExecutor(max_workers=4) as pool:
        write_csv(args.output, [row for group in pool.map(compare, cases) for row in group])
