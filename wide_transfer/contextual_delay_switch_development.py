"""Stress a fixed contextual delay learner under switching public targets."""

import argparse
from concurrent.futures import ProcessPoolExecutor
from itertools import product
from pathlib import Path

from confirmatory.study import write_csv
from wide_transfer import contextual_delay_model_development as model
from wide_transfer.panel import REGIMES


RATES = 0., .025, .10, .22


def compare(identity):
    rate, law, draw = identity

    class WhileContextsChange(model.ContextLag):
        def initialize(self):
            super().initialize()
            targets = [self.targets[0]]
            for _ in range(self.horizon):
                switch, following = self.rng.random(), self.rng.randrange(3)
                targets.append(following if switch < rate else targets[-1])
            self.targets = tuple(targets)

    design = model.make_design('public_context', variant=WhileContextsChange)
    return [dict(row, switch_rate=rate) for row in model.compare(('public_context', law, draw), design=design)]


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output', type=Path, required=True)
    args = parser.parse_args()
    cases = product(RATES, REGIMES, range(2267000, 2267012))
    with ProcessPoolExecutor(max_workers=4) as pool:
        write_csv(args.output, [row for group in pool.map(compare, cases) for row in group])
