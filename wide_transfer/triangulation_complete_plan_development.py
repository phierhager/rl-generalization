"""Measure terminal payoff coverage when exploration always completes a legal plan."""

import argparse
from collections import Counter
from functools import lru_cache
from itertools import product
from pathlib import Path
from random import Random

import numpy as np

from confirmatory.study import write_csv
from wide_transfer.reply_composition_external_tasks import WeightedTriangulation, triangulate


SIZE = WeightedTriangulation.SIZE
LAWS = {'stationary': (False, False), 'dynamics': (True, False), 'objective': (False, True)}
FITTING, ASSESSMENT = 128, 256


@lru_cache(maxsize=None)
def subdivisions(left, right):
    if right - left < 2:
        return Counter({(): 1})
    counts = Counter()
    for pivot in (left + 1, (left + right) // 2, right - 1):
        for (first, a), (second, b) in product(subdivisions(left, pivot).items(), subdivisions(pivot, right).items()):
            counts[tuple(sorted(((left, right), *first, *second)))] += a * b
    return counts


def draws(namespace, count):
    rng = Random(f'triangulation-complete-public-plans:{namespace}')
    for trial in range(count):
        yield trial, tuple(rng.randint(1, 7) for _ in range(SIZE))


def plan_costs(plans, weights, *, changed_dynamics):
    values = np.asarray(weights)
    left, right = np.moveaxis(plans, 2, 0)
    span = right - left
    prices = values[left] + values[right] + span * (SIZE - span)
    if changed_dynamics:
        prices += 2 * values[left] * values[right]
    return prices


def gain(prices, bottleneck):
    cost = prices.max(axis=1) if bottleneck else prices.sum(axis=1)
    optimal = cost.min()
    return np.maximum(0., 1. - .08 * (cost - optimal)), int(optimal)


def analysis():
    counts = subdivisions(0, SIZE - 1)
    frequencies = np.asarray(list(counts.values())) / (3 ** (SIZE - 2))
    if not np.isclose(frequencies.sum(), 1.):
        raise ValueError('include every labeled complete choice sequence exactly once')
    plans = np.asarray([tuple(edge for edge in tree if edge != (0, SIZE - 1)) for tree in counts])
    training = {law: np.zeros(len(plans)) for law in LAWS}
    for _, weights in draws('fit', FITTING):
        for law, (altered, bottleneck) in LAWS.items():
            prices = plan_costs(plans, weights, changed_dynamics=altered)
            training[law] += gain(prices, bottleneck)[0]
    fixed = {law: int(score.argmax()) for law, score in training.items()}

    for draw, weights in draws('assessment', ASSESSMENT):
        values = {}
        for law, (altered, bottleneck) in LAWS.items():
            prices = plan_costs(plans, weights, changed_dynamics=altered)
            values[law], minimum = gain(prices, bottleneck)
            if minimum != triangulate(weights, 0, SIZE - 1, altered, bottleneck)[0]:
                raise ValueError('the complete program enumeration disagrees with the native optimal value')
        original = int(values['stationary'].argmax())
        for law, scores in values.items():
            yield dict(draw=draw, law=law, complete_sequences=3 ** (SIZE - 2), distinct_trees=len(plans),
                       random_gain=float(frequencies @ scores), random_positive=float(frequencies @ (scores > 0)),
                       random_near_oracle=float(frequencies @ (scores >= .80)),
                       fixed_plan_gain=scores[fixed[law]], old_goal_gain=scores[original],
                       contradicts_original=float(frequencies @ (abs(scores - values['stationary']) > 1e-12)))


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output', type=Path, required=True)
    args = parser.parse_args()
    write_csv(args.output, list(analysis()))
