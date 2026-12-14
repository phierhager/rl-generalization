"""Compute the optimal adaptive query budget within the sparse decision-table class."""

import argparse
from collections import Counter
from pathlib import Path

from confirmatory.study import write_csv
from wide_transfer.offline_terminal_context_information import BLOCKS, CONTEXTS, FULL, WORLDS, counts, multiplicity


LOGS = CONTEXTS**BLOCKS


def remap(mask, permutation):
    result = 0
    while mask:
        bit = mask & -mask
        result |= 1 << permutation[bit.bit_length() - 1]
        mask ^= bit
    return result


def relabel(first, second, law):
    if ((law >> first) ^ (law >> second)) & 1:
        return law ^ (1 << first) ^ (1 << second)
    return law


def orbit_representatives():
    flips = [tuple(law ^ (1 << field) for law in range(WORLDS)) for field in range(CONTEXTS)]
    swaps = [tuple(relabel(field, field + 1, law) for law in range(WORLDS)) for field in range(CONTEXTS - 1)]
    representatives = [-1] * (FULL + 1)
    for group in range(FULL + 1):
        if representatives[group] >= 0:
            continue
        representatives[group] = group
        queue = [group]
        for prior in queue:
            for permutation in (*flips, *swaps):
                sibling = remap(prior, permutation)
                if representatives[sibling] < 0:
                    representatives[sibling] = group
                    queue.append(sibling)
    return representatives


def trial_outcomes():
    base = Counter()
    for sizes in counts(BLOCKS, CONTEXTS):
        matching = sum(1 << law for law in range(WORLDS)
                       if sum(number for i, number in enumerate(sizes) if (law >> i) & 1) <= 1)
        base[matching] += multiplicity(sizes)
    assert sum(base.values()) == LOGS
    return [tuple((remap(mask, tuple(law ^ table for law in range(WORLDS))), weight) for mask, weight in base.items())
            for table in range(WORLDS)]


def transitions(representatives):
    outcomes = trial_outcomes()
    states = sorted(set(representatives))
    options, greedy = {}, {}
    for group in states:
        rows = []
        for pairs in outcomes:
            following = Counter()
            for positive, weight in pairs:
                correct, incorrect = representatives[group & positive], representatives[group & (FULL ^ positive)]
                following[correct] += weight
                following[incorrect] += weight
            following.pop(0, None)
            rows.append(tuple(following.items()))
        options[group] = tuple(rows)
        greedy[group] = min(range(WORLDS), key=lambda table: sum(followup.bit_count()**2 * weight
                                                                 for followup, weight in rows[table]))
    return options, greedy


def identification(budget):
    states, greedy = transitions(orbit_representatives())
    preferred = {group: int(group.bit_count() == 1) for group in states}
    greedy_values, random = preferred.copy(), preferred.copy()
    for episodes in range(1, budget + 1):
        next_optimal, next_greedy, next_random = {}, {}, {}
        for group, options in states.items():
            next_optimal[group] = max(sum(weight * preferred[child] for child, weight in option) for option in options)
            next_greedy[group] = sum(weight * greedy_values[child] for child, weight in options[greedy[group]])
            next_random[group] = sum(weight * random[child] for option in options for child, weight in option)
        preferred, greedy_values, random = next_optimal, next_greedy, next_random
        denominator = WORLDS * LOGS**episodes
        yield dict(episodes=episodes, optimal=preferred[FULL] / denominator, greedy=greedy_values[FULL] / denominator,
                   random=random[FULL] / (denominator * WORLDS**episodes), equivalence_classes=len(states))


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output', type=Path, required=True)
    parser.add_argument('--budget', type=int, default=32)
    args = parser.parse_args()
    write_csv(args.output, list(identification(args.budget)))
