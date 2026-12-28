"""Enumerate value-relevant identification after one and two sparse-payoff trials."""

import argparse
from collections import defaultdict
from functools import cache
from itertools import permutations
from math import comb, log2
from pathlib import Path

from confirmatory.study import write_csv


HORIZON, THRESHOLD = 8, 6
MENU = tuple(range(4))
MAPS = tuple(permutations(MENU, 3))
COARSE = tuple((command,) * 3 for command in MENU)
START = (1 << len(MAPS)) - 1


def cue_counts(frequencies):
    for first in range(HORIZON + 1):
        for second in range(HORIZON - first + 1):
            third = HORIZON - first - second
            counts = first, second, third
            mass = comb(HORIZON, first) * comb(HORIZON-first, second)
            for weight, count in zip(frequencies, counts, strict=True):
                mass *= weight ** count
            yield counts, mass


def evaluate(name, frequencies):
    distribution = tuple(cue_counts(frequencies))
    assignments = MAPS + COARSE

    def hits(counts, candidate, true):
        return sum(count for count, chosen, target in zip(counts, candidate, true, strict=True) if chosen == target)

    partitions, predicted = {}, {}
    for candidate in assignments:
        rows, gains = [], [0.] * len(MAPS)
        for counts, mass in distribution:
            by_result = defaultdict(int)
            for index, true in enumerate(MAPS):
                correct = hits(counts, candidate, true)
                visible = correct if correct >= THRESHOLD else 0
                by_result[visible] |= 1 << index
                gains[index] += visible/HORIZON * mass
            rows.append((mass, tuple(by_result.values())))
        partitions[candidate], predicted[candidate] = rows, gains

    @cache
    def evidence(mask, candidate):
        totals = defaultdict(float)
        size = mask.bit_count()
        for mass, possibilities in partitions[candidate]:
            for group in possibilities:
                posterior = group & mask
                if posterior:
                    totals[posterior] += mass * posterior.bit_count()/size
        return tuple(totals.items())

    @cache
    def robust_gain(mask):
        possible = [index for index in range(len(MAPS)) if mask & (1 << index)]
        return max(min(predicted[candidate][index] for index in possible) for candidate in assignments)

    @cache
    def targeted(mask, goal):
        if goal == 'entropy':
            preference = lambda state: -log2(state.bit_count())
        else:
            preference = robust_gain
        return max(MAPS, key=lambda action: round(sum(probability * preference(state)
                                                      for state, probability in evidence(mask, action)), 14))

    for strategy in ('pooled', 'coordinated_uniform', 'adaptive_information', 'adaptive_gain'):
        cohorts = {START: 1.}
        for trials in (1, 2):
            next_cohorts = defaultdict(float)
            for mask, probability in cohorts.items():
                if strategy == 'pooled':
                    actions = COARSE
                elif strategy == 'coordinated_uniform':
                    actions = MAPS
                else:
                    goal = 'entropy' if strategy == 'adaptive_information' else 'gain'
                    actions = (targeted(mask, goal),)
                for candidate in actions:
                    for posterior, mass in evidence(mask, candidate):
                        next_cohorts[posterior] += probability * mass / len(actions)
            if abs(sum(next_cohorts.values())-1.) > 1e-10:
                raise ValueError('each experiment must retain the full mass of stochastic cue sequences and returns')
            cohorts = next_cohorts
            yield dict(cues=name, strategy=strategy, trials=trials,
                       remaining_maps=sum(mask.bit_count()*mass for mask,mass in cohorts.items()),
                       fully_identified=sum(mass for mask,mass in cohorts.items() if mask.bit_count()==1),
                       robust_gain=sum(robust_gain(mask)*mass for mask,mass in cohorts.items()),
                       qualified_80=sum(mass for mask,mass in cohorts.items() if robust_gain(mask)>=.80),
                       qualified_90=sum(mass for mask,mass in cohorts.items() if robust_gain(mask)>=.90),
                       stable_80_without_full_identification=sum(mass for mask,mass in cohorts.items()
                                                                 if robust_gain(mask)>=.80 and mask.bit_count()>1))


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output', type=Path, required=True)
    args = parser.parse_args()
    designs = (('uniform', (1/3, 1/3, 1/3)), ('rare_third', (.49, .50, .01)))
    write_csv(args.output, [row for label, frequencies in designs for row in evaluate(label, frequencies)])
