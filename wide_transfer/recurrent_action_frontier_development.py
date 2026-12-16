"""Measure gain and lease approval at different command budgets on fresh disclosed resets."""

import argparse
from concurrent.futures import ProcessPoolExecutor
from itertools import product
from pathlib import Path

from confirmatory.study import write_csv
from wide_transfer import recurrent_intervention_development as source
from wide_transfer.recurrent_entry_development import compare


CAPS = (3, 4, 6, 9, 13, None)
DRAWS = range(1840070, 1840076)


def case(identity):
    family, law, draw = identity
    seed = f'{family}:{law}:{draw}'
    rules, evidence = source.learn(family, law, seed)
    return [dict(family=family, law=law, draw=draw, cap=cap, rules=len(rules), **evidence,
                 **compare(family, law, seed, rules, source.Feedback, cap)) for cap in CAPS]


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output', type=Path, required=True)
    parser.add_argument('--workers', type=int, default=4)
    args = parser.parse_args()
    families = [name for name, spec in source.tasks.FAMILIES.items() if spec.qualified]
    work = list(product(families, ('dynamics', 'aliased', 'misdirected'), DRAWS))
    with ProcessPoolExecutor(max_workers=args.workers) as pool:
        outcomes = [row for rows in pool.map(case, work) for row in rows]
    write_csv(args.output, outcomes)
