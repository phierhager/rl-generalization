"""Compare the same feedback pipeline with and without a modular recoding search."""

import argparse
from concurrent.futures import ProcessPoolExecutor
from itertools import product
from pathlib import Path

from confirmatory.study import write_csv
from wide_transfer import public_rooted_role_external as design
from wide_transfer import trailer_feedback_development as feedback


def compare(identity):
    return [dict(row, decoder='modular' if affine else 'direct')
            for affine in (False, True) for row in feedback.case(identity, affine=affine)]


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output', type=Path, required=True)
    parser.add_argument('--workers', type=int, default=3)
    parser.add_argument('--smoke', action='store_true')
    args = parser.parse_args()
    if args.smoke:
        roster = product((design.tasks.TRAILER,), ('stationary', 'observation'), range(2089681, 2089682))
    else:
        roster = (*product((design.tasks.TRAILER,), ('stationary', 'observation'), range(2089690, 2089706)),
                  *product((design.tasks.MANIFOLD, design.tasks.HEDGE), ('stationary', 'observation'), range(2089706, 2089710)))
    with ProcessPoolExecutor(max_workers=args.workers) as pool:
        write_csv(args.output, [row for cases in pool.map(compare, roster) for row in cases])
