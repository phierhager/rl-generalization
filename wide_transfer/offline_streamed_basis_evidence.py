"""Measure the return information available under different basis-proposal logging policies."""

import argparse
from itertools import combinations
from math import ceil, comb, log, log1p
from pathlib import Path
from statistics import mean, stdev

from confirmatory.study import write_csv
from wide_transfer.public_program_external_tasks import StreamedBasis


CATALOGUES = 16384
FIT_INTERACTIONS = 22528


def rank(vectors):
    pivots = {}
    for vector in vectors:
        while vector and vector.bit_length() in pivots:
            vector ^= pivots[vector.bit_length()]
        if vector:
            pivots[vector.bit_length()] = vector
    return len(pivots)


def evaluate(entries, projected):
    entries = StreamedBasis.projection(entries, projected)
    vectors, weights = tuple(entry[1] for entry in entries), tuple(entry[2] for entry in entries)
    dimension = rank(vectors)
    eligible = {subset: sum(weights[index] for index in subset) for subset in combinations(range(len(entries)), dimension)
                if rank(vectors[index] for index in subset) == dimension}
    minimum, maximum = min(eligible.values()), max(eligible.values())
    low, high = sum(value == minimum for value in eligible.values()), sum(value == maximum for value in eligible.values())
    coincident = len(eligible) if minimum == maximum else 0
    cheapest = tuple(sorted(sorted(range(len(entries)), key=lambda i: weights[i])[:dimension]))
    cost_only = int(cheapest in eligible)
    # Lowest weight at the required rank is an exact witness for the minimizing objective.
    return {
        'uniform_all_commands': tuple(value / 4**len(entries) for value in (low, high, coincident)),
        'binary_commitments': tuple(value / 2**len(entries) for value in (low, high, coincident)),
        'rank_sized_subset': tuple(value / comb(len(entries), dimension) for value in (low, high, coincident)),
        'independent_subset': tuple(value / len(eligible) for value in (low, high, coincident)),
        'cheapest_rank_sized_subset': (cost_only, cost_only * (minimum == maximum), cost_only * (minimum == maximum)),
        'rank_and_cost_witness': (1, int(minimum == maximum), int(minimum == maximum)),
    }


def chances(records):
    blocks = tuple(tuple(values) for values in zip(*records, strict=True))
    averages = tuple(mean(values) for values in blocks)
    errors = tuple(stdev(values) / len(values)**.5 for values in blocks)
    minimizing, maximizing, both = (value**StreamedBasis.rounds for value in averages)
    distinguishing = minimizing + maximizing - 2 * both
    return averages, errors, minimizing, maximizing, distinguishing


def report(seed):
    world = StreamedBasis(seed, 'stationary')
    worlds = {projected: {} for projected in (False, True)}
    for _ in range(CATALOGUES // StreamedBasis.rounds):
        world.initialize()
        for entries in world.lists:
            for projected, methods in worlds.items():
                for name, results in evaluate(entries, projected).items():
                    methods.setdefault(name, []).append(results)
    episodes = FIT_INTERACTIONS // (world.horizon + 1)
    for projected, methods in worlds.items():
        for name, records in methods.items():
            block, error, min_success, max_success, distinguishes = chances(records)
            required = 1 if distinguishes == 1 else ceil(log(.05) / log1p(-distinguishes))
            yield dict(projection=projected, policy=name, catalogues=len(records), fit_episodes=episodes,
                       block_minimum=block[0], block_minimum_se=error[0], block_maximum=block[1], block_maximum_se=error[1],
                       episode_minimum=min_success, episode_maximum=max_success, distinguishes=distinguishes,
                       expected_fit_distinguishing=episodes * distinguishes, episodes_for_95_percent=required)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output', required=True, type=Path)
    parser.add_argument('--seed', default='disclosed-basis-information-dec14')
    args = parser.parse_args()
    write_csv(args.output, list(report(args.seed)))
