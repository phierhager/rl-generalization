"""Compare fixed reply lags and checked windows on disclosed dynamics edits."""

import argparse
from concurrent.futures import ProcessPoolExecutor
from itertools import product
from pathlib import Path
from unittest.mock import patch

from confirmatory.study import write_json
from wide_transfer import live_readout_decision_development as live
from wide_transfer import live_readout_timing_development as timing
from wide_transfer import readout_response_window as learner


DRAWS = tuple(range(1973300, 1973304))
LAWS = 'stationary', 'dynamics', 'objective', 'observation', 'actions'


def run(world, reference, seed, floor, score, arm, **kwargs):
    compared = learner.ARMS[live.ARMS.index(arm)]
    return learner.run(world, reference, seed, floor, score, compared, **kwargs)


def case(identity):
    with patch.multiple(live, run=run, control=learner.control):
        result = live.case(identity, verify_attempt=timing.verify_attempt)
    result['arms'] = dict(zip(learner.ARMS, result['arms'].values(), strict=True))
    return result


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output', type=Path, required=True)
    args = parser.parse_args()
    with ProcessPoolExecutor(max_workers=4) as pool:
        write_json(args.output, list(pool.map(case, product(live.PANELS, LAWS, DRAWS))))
