"""Separate visited contexts and rule count in blind recurrent-policy repair."""

import argparse
from concurrent.futures import ProcessPoolExecutor
from functools import partial
from itertools import product
from pathlib import Path

from confirmatory.study import write_csv
from wide_transfer.recurrent_pressure_admission_development import short_admission
from wide_transfer.recurrent_reached_context_development import reached_contexts
from wide_transfer.recurrent_residual_development import PANELS, propose_with_edits
from wide_transfer.recurrent_residual_online_development import compare


NAMESPACE = 'disclosed-recurrent-context-capacity-online'
DRAWS = range(1842860, 1842868)


def case(task):
    settings = (('six_rules', {}), ('wider_rules', dict(rule_limit=12)),
                ('visited_and_wider', dict(rule_limit=12, context_selector=reached_contexts)))
    variants = [(name, dict(propose=partial(propose_with_edits, incumbent=True, **options), approval=short_admission))
                for name, options in settings]
    return list(compare(task, variants, NAMESPACE, metered=True))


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
