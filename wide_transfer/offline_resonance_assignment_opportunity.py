"""Separate the marginal information in support from gains of coordinated role assignments."""

import argparse
from collections import Counter
from fractions import Fraction
from functools import cache
from itertools import permutations, product
from math import ceil, comb
from pathlib import Path

from confirmatory.study import write_csv


ROLES, TONES, GROUPS, REQUIRED = 3, 3, 4, 10
PLANS = tuple(permutations(range(TONES)))
LABELS = tuple(product(range(TONES), repeat=ROLES))
IDENTITY = tuple(range(ROLES))
GRADE = Fraction(1_983, 2_000)
REGIMES = ('shared_tone_binding', 'separate_tone_binding', 'separate_tone_and_role_binding')


def report_group_discovery(resets):
    """Bound recovery of all report groups when the observation windows are supplied."""
    def dominant(probability):
        return sum(comb(5, count) * probability ** count * (1-probability) ** (5-count)
                   for count in range(3, 6))

    error = Fraction(37, 1_000)
    majority = (dominant(1-error) + 2*dominant(error/2)) / TONES
    cross_pairs = comb(ROLES, 2) * TONES ** 2
    missing = cross_pairs * (1-majority ** 2) ** (resets*GROUPS)
    return max(Fraction(0), 1-missing)


def convolve(first, second):
    result = Counter()
    for hits, frequency in first.items():
        for more, count in second.items():
            result[hits + more] += frequency * count
    return result


@cache
def world_histogram(role_assignment, tone_assignments):
    group = Counter(sum(labels[role_assignment[role]] == tone_assignments[role][labels[role]]
                        for role in range(ROLES)) for labels in LABELS)
    total = Counter({0: 1})
    for _ in range(GROUPS):
        total = convolve(total, group)
    return total


def policy_bank(kind):
    if kind == 'shared_tone_binding':
        return [(IDENTITY, (mapping,)*ROLES) for mapping in PLANS]
    roles = (IDENTITY,) if kind == 'separate_tone_binding' else tuple(permutations(range(ROLES)))
    return list(product(roles, product(PLANS, repeat=ROLES)))


def counts(roles, tones):
    hits = world_histogram(roles, tones)
    successes = sum(hits.get(count, 0) for count in range(REQUIRED, ROLES*GROUPS + 1))
    score = sum(hits.get(count, 0) * count for count in range(REQUIRED, ROLES*GROUPS + 1))
    return successes, score


def without_replacement(misses, resets, group_outcomes):
    size = sum(misses.values())
    full_passes, remainder = divmod(resets, size)
    product_of_misses = 1
    polynomial = [1, *([0] * remainder)]
    for probability, frequency in misses.items():
        missed = int(probability * group_outcomes)
        product_of_misses *= missed ** frequency
        for _ in range(frequency):
            for degree in range(remainder, 0, -1):
                polynomial[degree] += missed * polynomial[degree-1]
    return 1 - Fraction(product_of_misses ** full_passes * polynomial[remainder],
                        group_outcomes ** resets * comb(size, remainder))


def outcomes(kind):
    bank = policy_bank(kind)
    decision_count = ROLES * GROUPS
    group_outcomes = len(LABELS) ** GROUPS
    misses = Counter()
    expected_gain = Fraction(0)
    for roles, tones in bank:
        successes, score = counts(roles, tones)
        misses[Fraction(group_outcomes-successes, group_outcomes)] += 1
        expected_gain += score * GRADE
    expected_gain /= len(bank) * group_outcomes * decision_count

    def first_positive(resets):
        return 1 - sum(probability ** resets * count for probability, count in misses.items())/len(bank)

    # A uniformly sampled mapping in each reset has the same relative-law distribution in every world.
    single = first_positive(1)
    return dict(prior_model=kind, possible_bindings=len(bank), one_reset=float(single),
                probability_exact=str(single), gain=float(expected_gain),
                sixteen_resets_requery_one=float(first_positive(16)),
                sixteen_resets_draw_new=float(1-(1-single)**16),
                sixteen_resets_distinct=float(without_replacement(misses, 16, group_outcomes)),
                forty_eight_resets_draw_new=float(1-(1-single)**48),
                any_sixteen_probe_detection_upper=float(min(1, 16*single)),
                min_probes_for_95pct_detection=ceil(Fraction(19, 20)/single),
                permanently_zero_plans=misses[Fraction(1)])


def restrict_shared(kind):
    possible_worlds = policy_bank(kind)
    total = len(LABELS) ** GROUPS
    gains, misses = [], []
    for roles, tones in possible_worlds:
        candidates = [counts(roles, tuple(tuple(shared.index(tone) for tone in binding) for binding in tones))
                      for shared in PLANS]
        gains.append(Fraction(max(score for _, score in candidates), total * ROLES * GROUPS) * GRADE)
        chance = sum(Fraction(positive, total) for positive, _ in candidates) / len(candidates)
        misses.append((1-chance) ** 16)
    return dict(prior_model=kind, worlds=len(possible_worlds), shared_candidates=len(PLANS),
                mean_best_gain=float(sum(gains)/len(gains)), worst_best_gain=float(min(gains)),
                worlds_where_all_queries_fail=sum(miss == 1 for miss in misses),
                worlds_where_best_shared_reaches_80=sum(gain >= Fraction(4, 5) for gain in gains),
                sixteen_shared_queries_find_payoff=float(1-sum(misses)/len(misses)))


if __name__ == '__main__':
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument('--output', required=True, type=Path)
    cli.add_argument('--excluded-models', required=True, type=Path)
    args = cli.parse_args()
    write_csv(args.output, [outcomes(kind) for kind in REGIMES])
    write_csv(args.excluded_models, [restrict_shared(kind) for kind in REGIMES])
    print(f'16-reset report group recovery lower bound = {float(report_group_discovery(16)):.10f}')
