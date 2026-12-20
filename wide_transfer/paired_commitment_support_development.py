"""Check whether only the chosen action pair needs repeated source support."""

import argparse
from concurrent.futures import ProcessPoolExecutor
from itertools import product
from pathlib import Path
from statistics import mean

from confirmatory.study import write_csv
from wide_transfer import paired_commitment_credit_development as base


RESERVED, DRAWS = 2324739, range(2324740, 2324756)
BUDGETS = 16, 32
ARMS = 'whole_table', 'chosen_pairs'


def measure(identity):
    (family, law), draw = identity
    panel = base.disclosed
    seed = f'disclosed-paired-commitment-support:{family}:{law}:{draw}'
    total = base.SHAPE + base.CHECK + max(BUDGETS)
    data, commands, spent, failed = base.source.evidence.gather(
        panel, family, law, f'{seed}:fit', total,
        lambda allowed, fallback: base.source.evidence.Uniform(allowed, fallback, f'{seed}:uniform'))
    if failed or len(data) != total:
        raise ValueError('candidate support comparisons require the same complete fitting data')
    separate = base.SHAPE + base.CHECK
    pattern = base.infer(data[:base.SHAPE])
    ready = pattern is not None and all(base.decisions(row, pattern) for row in data[base.SHAPE:separate])
    records = []
    for budget, arm in product(BUDGETS, ARMS):
        result = dict(family=family, law=law, draw=draw, arm=arm, fit_resets=budget, source_charge=spent,
                      qualified=ready, selected=False, gain=0.)
        if not ready:
            records.append(result)
            continue
        training = [(base.decisions(row, pattern), row[-1]) for row in data[separate:separate + budget]]
        if any(not block for block, _ in training):
            records.append(result)
            continue
        choices = base.fit(training, commands, pattern, 'joint_commitment', local_support=arm == 'chosen_pairs')
        if choices:
            results, _, cost, error = base.source.evidence.gather(
                panel, family, law, f'{seed}:assessment', base.ASSESS,
                lambda _, fallback: base.Program(pattern, choices, fallback))
            if error or len(results) != base.ASSESS:
                raise ValueError('each policy needs complete independent protected assessment')
            result.update(selected=True, bindings=len(choices), gain=mean(row[-1] for row in results),
                          assessment_charge=cost)
        records.append(result)
    return records


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output', type=Path, required=True)
    parser.add_argument('--workers', type=int, default=5)
    parser.add_argument('--smoke', action='store_true')
    args = parser.parse_args()
    draws = (RESERVED,) if args.smoke else DRAWS
    with ProcessPoolExecutor(max_workers=args.workers) as executor:
        output = [row for group in executor.map(measure, product(base.CASES, draws)) for row in group]
    write_csv(args.output, output)
