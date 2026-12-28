"""Separate changes in traversal order from changes in local command effects."""

import argparse
from functools import lru_cache
from pathlib import Path
from random import Random

from confirmatory.study import write_csv


MODES = 'stationary', 'reordered_frontier', 'rebound_commands'
DRAWS = 128


def split_cost(weights, left, right, pivot, structural_cost):
    length = right - left
    skew = abs(left + right - 2 * pivot)
    return weights[left] + weights[right] + length * (len(weights) - length) + structural_cost * skew ** 2


def pivots(left, right):
    return left + 1, (left + right) // 2, right - 1


@lru_cache(maxsize=32768)
def best(weights, left, right, structural_cost):
    if right - left < 2:
        return 0, 0
    candidates = []
    for index, pivot in enumerate(pivots(left, right)):
        charge = split_cost(weights, left, right, pivot, structural_cost)
        a, _ = best(weights, left, pivot, structural_cost)
        b, _ = best(weights, pivot, right, structural_cost)
        candidates.append((charge + a + b, index))
    return min(candidates)


def execute(weights, structural_cost, mode, *, sequence=None):
    remaining = [(0, len(weights) - 1)]
    requests, targets, tree = [], [], []
    charge = 0
    while remaining:
        age = len(requests)
        left, right = remaining.pop(0 if mode == 'reordered_frontier' and age else -1)
        action = (best(weights, left, right, structural_cost)[1] if sequence is None else sequence[age])
        executed = (action + 1) % 3 if mode == 'rebound_commands' and age else action
        pivot = pivots(left, right)[executed]
        charge += split_cost(weights, left, right, pivot, structural_cost)
        remaining.extend((a, b) for a, b in ((left, pivot), (pivot, right)) if b - a > 1)
        requests.append(action)
        targets.append((left, right))
        tree.append((left, right, pivot))
    return dict(commands=tuple(requests), order=tuple(targets), tree=tuple(sorted(tree)), cost=charge)


def study():
    for draw in range(DRAWS):
        rng = Random(f'irreversible-graph-order-invariance:{draw}')
        weights = tuple(rng.randint(1, 7) for _ in range(rng.randint(8, 11)))
        for structural_cost in (0, 3):
            nominal = execute(weights, structural_cost, 'stationary')
            optimum, _ = best(weights, 0, len(weights) - 1, structural_cost)
            if nominal['cost'] != optimum:
                raise ValueError('the nominal closed-loop policy must implement the computed optimum')
            for mode in MODES:
                fixed = execute(weights, structural_cost, mode, sequence=nominal['commands'])
                closed = execute(weights, structural_cost, mode)
                if mode == 'reordered_frontier' and closed['tree'] != nominal['tree']:
                    raise ValueError('changing only traversal must preserve the tree under local feedback')
                yield dict(draw=draw, bias=structural_cost, mode=mode, changed_feedback_order=closed['order'] != nominal['order'],
                           fixed_excess=fixed['cost'] - optimum, feedback_excess=closed['cost'] - optimum,
                           fixed_score=max(0., 1. - .03 * (fixed['cost'] - optimum)),
                           feedback_score=max(0., 1. - .03 * (closed['cost'] - optimum)))


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output', type=Path, required=True)
    args = parser.parse_args()
    write_csv(args.output, list(study()))
