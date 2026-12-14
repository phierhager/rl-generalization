"""Compare protected fragment transformations with archived refitting."""

import argparse
from concurrent.futures import ProcessPoolExecutor
from itertools import product
from pathlib import Path

from confirmatory.study import write_csv
from wide_transfer import aggregate_fragment_fast_repair as fast
from wide_transfer import aggregate_fragment_live_development as live
from wide_transfer import aggregate_fragment_service as original


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output', type=Path, required=True)
    parser.add_argument('--workers', type=int, default=3)
    args = parser.parse_args()
    live.METHODS = (('archive_estimation', original.run, live.study.PRIMARY),
                    ('archive_transformations', fast.run, live.study.PRIMARY))
    families = (live.design.tasks.PLASTIC,)
    cases = (*product(families, ('dynamics', 'objective', 'observation', 'actions'), range(2088060, 2088076)),
             *product(families, ('stationary', 'aliased', 'misdirected'), range(2088076, 2088084)))
    with ProcessPoolExecutor(max_workers=args.workers) as pool:
        rows = [row for outcome in pool.map(live.compare, cases, chunksize=2) for row in outcome]
    write_csv(args.output, rows)


if __name__ == '__main__':
    main()
