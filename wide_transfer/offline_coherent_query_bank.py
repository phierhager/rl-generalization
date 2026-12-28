"""Predict sparse payoff discovery with a matched bank of direct and scrambled queries."""

import argparse
from collections import Counter
from fractions import Fraction
from itertools import permutations, product
from math import comb, prod
from pathlib import Path

from confirmatory.study import write_csv
from wide_transfer.offline_resonance_assignment_opportunity import without_replacement


LABELS, COMMANDS, COMMITMENTS, REQUIRED = 3, 4, 8, 6
BUDGET = 8


def threshold_probability(probability):
    return sum(comb(COMMITMENTS, hits) * probability ** hits * (1-probability) ** (COMMITMENTS-hits)
               for hits in range(REQUIRED, COMMITMENTS+1))


def forecast():
    correct = tuple(range(LABELS))
    rows = tuple(permutations(range(COMMANDS), LABELS))
    bank_types = Counter(sum(action == target for action, target in zip(row, correct, strict=True)) for row in rows)
    misses = Counter()
    for hits, count in bank_types.items():
        misses[1-threshold_probability(Fraction(hits, LABELS))] += count
    coherent_single = 1-sum(miss*count for miss,count in misses.items())/len(rows)
    coherent_any = without_replacement(misses,BUDGET,LABELS**COMMITMENTS)

    first = hits_any = Fraction(0)
    pool_count = comb(len(rows), BUDGET)
    types = tuple(sorted(bank_types.items()))
    for draw in product(*(range(count+1) for _, count in types)):
        if sum(draw) != BUDGET:
            continue
        correct_total = sum(hits * amount for (hits, _), amount in zip(types, draw, strict=True))
        multiplicity = prod(comb(available, amount) for (_, available), amount in zip(types, draw, strict=True))
        weight = Fraction(multiplicity, pool_count)
        success = threshold_probability(Fraction(correct_total, LABELS*BUDGET))
        first += weight * success
        hits_any += weight * (1 - (1-success)**BUDGET)
    pooled = Fraction(COMMANDS-1,COMMANDS) * threshold_probability(Fraction(1,LABELS))
    return [dict(program=label,one_query=float(p1),any_payoff_eight=float(p8),expected_positive_eight=float(BUDGET*p1),
                 one_query_exact=str(p1),any_payoff_eight_exact=str(p8))
            for label,p1,p8 in (('repeat_public_pair',pooled,1-(1-pooled)**BUDGET),
                                ('matched_scrambled_bank',first,hits_any),
                                ('distinct_coherent_bank',coherent_single,coherent_any))]


if __name__ == '__main__':
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument('--output', type=Path, required=True)
    args = cli.parse_args()
    write_csv(args.output, forecast())
