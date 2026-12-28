"""Compute the exact unseen-action frontier under a falsifiable interval assumption."""

import argparse
from itertools import accumulate, product
from math import exp
from pathlib import Path
from random import Random
from statistics import mean

from confirmatory.study import write_csv


SIZE = 65
WIDTHS = (1, 4, 8, 16)
BUDGETS = (0, 1, 2, 4, 8, 16, 32)
UNIFORM_DRAWS = 512


def action_weights(size, centered):
    weights = [exp(-.5 * ((action - .5 * (size - 1)) / (.17 * size)) ** 2) if centered else 1.
               for action in range(1, size - 1)]
    total = sum(weights)
    return (0., *(weight / total for weight in weights), 0.)


def certified(probes, minimum_gap):
    # A compatible gap of the minimum width can cover any unseen action in a sufficiently long run.
    return tuple(action for left, right in zip(probes, probes[1:])
                 if right - left - 1 < minimum_gap for action in range(left + 1, right))


def optimal_probes(weights, minimum_gap, budget):
    interior = tuple(accumulate(weights, initial=0.))
    last = len(weights) - 1
    layers = [{0: (0., (0,))}]
    for _ in range(budget + 1):
        current = {}
        for right in range(1, last + 1):
            possibilities = []
            for left, (value, probes) in layers[-1].items():
                if left < right:
                    added = interior[right] - interior[left + 1] if right - left - 1 < minimum_gap else 0.
                    possibilities.append((value + added, (*probes, right)))
            if possibilities:
                current[right] = max(possibilities, key=lambda row: row[0])
        layers.append(current)
    choices = [layer[last] for layer in layers[1:] if last in layer]
    return max(choices, key=lambda row: (row[0], -len(row[1])))[1]


def outcomes(weights, minimum_gap, probes):
    starts = range(1, len(weights) - minimum_gap)
    compatible = tuple(left for left in starts if all(not left <= site < left + minimum_gap for site in probes))
    selected = certified(probes, minimum_gap)
    if any(left <= action < left + minimum_gap for action, left in product(selected, compatible)):
        raise ValueError('the certificate exposed a compatible counterexample')
    return (sum(weights[action] for action in selected),
            1. - len(compatible) / len(starts), len(selected), len(probes) - 2)


def study():
    rng = Random(105934)
    for centered, width, budget in product((False, True), WIDTHS, BUDGETS):
        weights = action_weights(SIZE, centered)
        optimal = optimal_probes(weights, width, budget)
        uniform = [(0, *sorted(rng.sample(range(1, SIZE - 1), budget)), SIZE - 1) for _ in range(UNIFORM_DRAWS)]
        for arm, experiments in (('optimal_unseen_mass', (optimal,)), ('uniform_queries', uniform)):
            values = [outcomes(weights, width, probes) for probes in experiments]
            mass, detected, distinct, acquisition = (mean(column) for column in zip(*values, strict=True))
            yield dict(actions=SIZE, concentration='centered' if centered else 'uniform', minimum_gap=width,
                       query_budget=budget, experiment=arm, schedules=len(values), mean_queries=acquisition,
                       certified_unseen_mass=mass, certified_unseen_actions=distinct, detected_holes=detected)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output', type=Path, required=True)
    args = parser.parse_args()
    write_csv(args.output, list(study()))
