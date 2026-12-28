"""Compute exact query budgets for compatible partial decision bindings."""

import argparse
from itertools import permutations
from math import ceil, log, log1p
from pathlib import Path

from confirmatory.study import write_csv


def conflict(left, right):
    return any(left[slot] != right[slot] for slot in left.keys() & right.keys())


def minimum_cover(hypotheses):
    """Partition hypotheses into the fewest mutually compatible complete queries."""
    neighbors = tuple({j for j, other in enumerate(hypotheses) if conflict(binding, other)}
                      for binding in hypotheses)
    order = tuple(sorted(range(len(hypotheses)), key=lambda i: (-len(neighbors[i]), i)))

    def color_groups(index, groups, budget):
        if index == len(order):
            return tuple(tuple(group) for group in groups)
        node = order[index]
        for group in groups:
            if group.isdisjoint(neighbors[node]):
                group.add(node)
                result = color_groups(index + 1, groups, budget)
                group.remove(node)
                if result is not None:
                    return result
        if len(groups) < budget:
            return color_groups(index + 1, [*groups, {node}], budget)
        return None

    for budget in range(len(hypotheses) + 1):
        partition = color_groups(0, [], budget)
        if partition is not None:
            return tuple({slot: command for index in group for slot, command in hypotheses[index].items()}
                         for group in partition)
    raise ValueError('each individual binding must admit its own query')


def examples():
    bindings = list(permutations(range(3)))
    disjoint = [{(role, cue): command for cue, command in enumerate(binding)}
                for role in range(3) for binding in bindings]
    cycle = [{(index - 1) % 5: 1, index: 0} for index in range(5)]
    return (('three disjoint roles', disjoint), ('five overlapping two-slot bindings', cycle))


def trials_per_program(per_trial, miss):
    return 1 if per_trial == 1. else ceil(log(miss) / log1p(-per_trial))


def experiment():
    for name, hypotheses in examples():
        cover = minimum_cover(hypotheses)
        matches = [sum(all(query.get(slot) == command for slot, command in binding.items()) for query in cover)
                   for binding in hypotheses]
        if not all(matches):
            raise ValueError('each hypothesis needs a complete matching query')
        for likelihood in (1., .8):
            repeats = trials_per_program(likelihood, .05)
            yield dict(example=name, hypotheses=len(hypotheses), distinct_queries=len(cover),
                       positive_probability=likelihood, repeats=repeats, miss_bound=(1-likelihood)**repeats,
                       planned_queries=len(cover)*repeats, separate_hypothesis_queries=len(hypotheses)*repeats)


if __name__ == '__main__':
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument('--output', type=Path, required=True)
    args = cli.parse_args()
    write_csv(args.output, list(experiment()))
