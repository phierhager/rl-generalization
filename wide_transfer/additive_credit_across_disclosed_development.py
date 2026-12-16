"""Apply the frozen additive-credit comparison to different disclosed mechanisms."""

import argparse
from concurrent.futures import ProcessPoolExecutor
from itertools import product
from pathlib import Path
from unittest.mock import patch

from confirmatory.study import write_csv
from wide_transfer import additive_return_transition_development as comparison
from wide_transfer import command_readout_evidence_development as readouts


DRAWS = range(2308300, 2308312)
LAWS = 'dynamics', 'observation'


def evaluate(case):
    family, law, draw = case
    with patch.object(comparison.previous, 'disclosed', readouts.FAMILIES[family]):
        return comparison.evaluate(((family, law), draw))


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output', type=Path, required=True)
    parser.add_argument('--workers', type=int, default=4)
    args = parser.parse_args()
    roster = product(readouts.FAMILIES, LAWS, DRAWS)
    with ProcessPoolExecutor(max_workers=args.workers) as pool:
        write_csv(args.output, [row for group in pool.map(evaluate, roster) for row in group])
