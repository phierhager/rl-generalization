"""Keep measuring smaller feasible policy changes when the frontier remains unresolved."""

import argparse
from concurrent.futures import ProcessPoolExecutor
from functools import partial
from importlib import import_module
from itertools import product
from pathlib import Path

from confirmatory.study import write_csv
from wide_transfer import block_displacement_frontier_development as study


DRAWS = range(2310310, 2310334)
HEDGED = 'hedged_unresolved_counts'
WORLDS = (*study.WORLDS, ('nonmonotone_fault', (0., 0., 0., .22, .22, .03, .04)))


class HedgedReviews(study.Reviews):
    def __init__(self):
        super().__init__()
        self.round = 0

    def next_count(self):
        self.round += 1
        highest = super().next_count()
        if highest is None or self.round % 4:
            return highest
        midpoint = (self.frontier + highest + 1)//2
        available = (size for size in range(self.frontier+1, highest) if self.unresolved(size))
        return min(available, key=lambda size: (abs(size-midpoint), -size), default=highest)


def evaluate(case, panels):
    (family, law), draw = case
    task = import_module(panels[family]).TASKS[family]
    seed = f'development-hedged-displacement-frontier:{family}:{law}:{draw}'
    contrast = study.oracle_contrast(task, law)
    returns, shocks, counts = study.observe_all_counts(contrast, seed)
    return [row for (world, risks), arm in product(WORLDS, (*study.ARMS, HEDGED))
            for row in study.one_replication(family, law, draw, arm, world, risks, task, contrast, returns, shocks, counts,
                                             reviews=HedgedReviews if arm == HEDGED else study.Reviews)]


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output', type=Path, required=True)
    parser.add_argument('--workers', type=int, default=4)
    parser.add_argument('--smoke', action='store_true')
    args = parser.parse_args()
    credit = study.prior.model.credit
    conditions = (*credit.order.CASES, *study.prior.ADDITIONAL_CASES)
    panels = {family: credit.panel.__name__ for family, _ in credit.order.CASES}
    panels.update({family: study.prior.additional.__name__ for family, _ in study.prior.ADDITIONAL_CASES})
    roster = product(conditions, DRAWS[:1] if args.smoke else DRAWS)
    with ProcessPoolExecutor(max_workers=args.workers) as pool:
        write_csv(args.output, [row for batch in pool.map(partial(evaluate, panels=panels), roster) for row in batch])
