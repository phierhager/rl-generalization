"""Test whether the first-loss pressure bound can sustain service without calendar renewal."""

import argparse
from concurrent.futures import ProcessPoolExecutor
from itertools import product
from pathlib import Path

from confirmatory.study import write_csv
from wide_transfer.monitored_composition_transfer import TOTAL
from wide_transfer.recurrent_option_online import approval
from wide_transfer.recurrent_residual_development import PANELS
from wide_transfer.recurrent_residual_online_development import compare


NAMESPACE = 'disclosed-recurrent-pressure-duration'
DRAWS = range(1842640, 1842652)


def continue_under_pressure(*args, **kwargs):
    accepted, audit = approval(*args, **kwargs)
    if accepted is None:
        return None, audit
    candidate, controller, gain_anchor, _requests = accepted
    # A candidate request costs at least one interaction. This meter outlasts
    # the experiment and leaves withdrawal to evidence from the same monitors.
    return (candidate, controller, gain_anchor, TOTAL), audit


def case(task):
    variants = [('fixed_renewal', dict(approval=approval)),
                ('first_loss_pressure', dict(approval=continue_under_pressure))]
    return list(compare(task, variants, NAMESPACE))


def report(output, workers):
    tasks = [(index, family, law, draw) for index, panel in enumerate(PANELS)
             for family, spec in panel.FAMILIES.items() if spec.qualified
             for law, draw in product(panel.regimes(family), DRAWS)]
    with ProcessPoolExecutor(max_workers=workers) as pool:
        records = [row for batch in pool.map(case, tasks, chunksize=2) for row in batch]
    write_csv(output, records)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output', type=Path, required=True)
    parser.add_argument('--workers', type=int, default=3)
    report(**vars(parser.parse_args()))
