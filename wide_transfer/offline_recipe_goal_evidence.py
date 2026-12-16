"""Compute what protected terminal payoffs reveal about an irreversible recipe goal."""

import argparse
from collections import Counter
from fractions import Fraction
from itertools import combinations, permutations, product
from pathlib import Path

from confirmatory.study import write_csv
from wide_transfer.offline_engraving_terminal_scarcity import multinomial


GOALS = tuple(permutations(range(3)))
ALL = (1 << len(GOALS)) - 1


def observations():
    """Group recipes that yield the same partition of successful goal hypotheses."""
    groups = Counter()
    for counts in product(range(5), repeat=3):
        if sum(counts) != 4:
            continue
        matching = Counter()
        for index, goal in enumerate(GOALS):
            target = tuple(counts[coordinate] for coordinate in goal)
            matching[target] |= 1 << index
        # A plan targeting no modeled recipe is possible and earns no credit in any law.
        groups[(0, *sorted(matching.values()))] += multinomial(counts)
    return tuple(sorted(groups.items()))


def next_score(state, matches):
    exact, one_miss = state
    correct = exact & matches
    return correct, (one_miss & matches) | (exact ^ correct)


def episode_graph(surfaces, heard):
    states = ((ALL, 0),)
    layers = []
    for _ in range(surfaces):
        indexes, nodes = {}, []
        for state in states:
            nodes.append(tuple(tuple(indexes.setdefault(next_score(state, mask), len(indexes)) for mask in choices)
                               for choices, _ in heard))
        layers.append(nodes)
        states = tuple(indexes)
    return layers, states


def optimize(layers, heard, continuation):
    for nodes in reversed(layers):
        continuation = [
            sum(mass * max(continuation[target] for target in targets)
                for targets, (_, mass) in zip(branches, heard, strict=True))
            for branches in nodes
        ]
    return continuation[0]


def refine(layers, heard, outcomes, values, graded):
    updated = []
    for live in range(ALL + 1):
        continuation = []
        for exact, one_miss in outcomes:
            positive = live & (exact | one_miss)
            failed = live ^ positive
            if graded:
                continuation.append(values[failed] + values[live & exact] + values[live & one_miss])
            else:
                continuation.append(values[failed] + values[positive])
        updated.append(optimize(layers, heard, continuation))
    return updated


def assess(surfaces, queries):
    if surfaces < 2 or queries < 0:
        raise ValueError('the terminal gate needs at least two surfaces and a nonnegative query budget')
    heard = observations()
    layers, outcomes = episode_graph(surfaces, heard)
    paths = sum(mass for _, mass in heard) ** surfaces
    terminal_gain = [
        optimize(layers, heard, [surfaces * (live & exact).bit_count() + (surfaces - 1) * (live & one_miss).bit_count()
                                 for exact, one_miss in outcomes])
        for live in range(ALL + 1)
    ]
    pair_ceil = max(Fraction(terminal_gain[(1 << first) | (1 << second)], 2 * surfaces * paths)
                    for first, second in combinations(range(len(GOALS)), 2))
    graded_gain, binary_gain = terminal_gain, terminal_gain
    graded_singleton = binary_singleton = [int(live.bit_count() == 1) for live in range(ALL + 1)]
    for budget in range(queries + 1):
        tests = len(GOALS) * paths**budget
        binary = Fraction(binary_gain[ALL], tests * paths * surfaces)
        graded = Fraction(graded_gain[ALL], tests * paths * surfaces)
        binary_id = Fraction(binary_singleton[ALL], tests)
        graded_id = Fraction(graded_singleton[ALL], tests)
        if not (0 <= binary <= graded <= 1 and 0 <= binary_id <= graded_id <= 1):
            raise ValueError('graded evidence must retain the choices available with a binary payoff')
        yield dict(surfaces=surfaces, budget=budget, laws=len(GOALS), max_pair_gain=float(pair_ceil),
                   binary_gain=float(binary), graded_gain=float(graded), binary_gain_exact=str(binary),
                   graded_gain_exact=str(graded), binary_singleton=float(binary_id),
                   graded_singleton=float(graded_id), graded_singleton_exact=str(graded_id))
        if budget == queries:
            break
        graded_gain = refine(layers, heard, outcomes, graded_gain, graded=True)
        binary_gain = refine(layers, heard, outcomes, binary_gain, graded=False)
        graded_singleton = refine(layers, heard, outcomes, graded_singleton, graded=True)
        binary_singleton = refine(layers, heard, outcomes, binary_singleton, graded=False)


if __name__ == '__main__':
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument('--surfaces', type=int, default=6)
    cli.add_argument('--budget', type=int, default=5)
    cli.add_argument('--output', type=Path, required=True)
    args = cli.parse_args()
    write_csv(args.output, list(assess(args.surfaces, args.budget)))
