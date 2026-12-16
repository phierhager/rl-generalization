"""Calculate the return cost of discarding order after a complete motif."""

import argparse
from collections import Counter, defaultdict
from fractions import Fraction
from itertools import permutations
from math import comb
from pathlib import Path

from confirmatory.study import write_csv
from wide_transfer.offline_resonance_assignment_opportunity import without_replacement


LABELS = 3
WINDOWS = 8
MIN_CORRECT = 7
MEAN_GRADE = Fraction(987, 1000)


def motif(tag):
    return tuple((tag + index) % LABELS for index in range(LABELS))


def validate_prediction_sufficiency():
    """Preserve the remaining report law in every bag state of the neutral model."""
    continuations = defaultdict(set)
    for tag in range(LABELS):
        words = motif(tag)
        for size in range(1, len(words) + 1):
            continuations[tuple(sorted(words[:size]))].add(words[size:])
    if any(len(values) != 1 for values in continuations.values()):
        raise ValueError('this count representation must predict the remaining motif exactly')
    if len({tuple(sorted(motif(tag))) for tag in range(LABELS)}) != 1:
        raise ValueError('all completed motifs must have the same counts')
    if len({motif(tag) for tag in range(LABELS)}) != LABELS:
        raise ValueError('the ordered motif must distinguish each tag')


def return_calculation():
    validate_prediction_sufficiency()
    policies = ('retain motif order', Fraction(1)), ('keep only completed counts', Fraction(1, LABELS)), (
        'uniform command at commitment', Fraction(1, 4))
    for policy, correctness in policies:
        probabilities = [(count, comb(WINDOWS, count) * correctness ** count * (1-correctness) ** (WINDOWS-count))
                         for count in range(MIN_CORRECT, WINDOWS + 1)]
        positive = sum(chance for _, chance in probabilities)
        expected = sum(Fraction(count, WINDOWS) * chance for count, chance in probabilities) * MEAN_GRADE
        yield dict(policy=policy, correctness=str(correctness), positive=str(positive),
                   positive_probability=float(positive), normalized_gain=str(expected),
                   normalized_mean_gain=float(expected))


def context_counts():
    return [((a, b, WINDOWS - a - b), comb(WINDOWS, a) * comb(WINDOWS - a, b))
            for a in range(WINDOWS + 1) for b in range(WINDOWS - a + 1)]


def binding_outcome(counts, query, binding):
    correct = sum(n for n, action, target in zip(counts, query, binding, strict=True) if action == target)
    return correct if correct >= MIN_CORRECT else 0


def binding_bank_calculation():
    # The reported payoff intervals for seven and eight correct commitments are disjoint.
    true = tuple(range(LABELS))
    bank = tuple(permutations(range(LABELS + 1), LABELS))
    cue_counts = context_counts()
    denominator = LABELS ** WINDOWS
    misses = Counter()
    for query in bank:
        misses[Fraction(sum(m for counts, m in cue_counts if binding_outcome(counts, query, true) == 0), denominator)] += 1
    alternatives = []
    for binding in bank:
        if binding == true:
            continue
        distribution = Counter()
        for query in bank:
            equal = sum(mass for counts, mass in cue_counts
                        if binding_outcome(counts, query, true) == binding_outcome(counts, query, binding))
            distribution[Fraction(equal, denominator)] += 1
        alternatives.append(distribution)
    for queries in (1, 2, 4, 8, 12, 16, 20, 24):
        surviving = [1 - without_replacement(dist, queries, denominator) for dist in alternatives]
        float_bounds = dict(unique_lower=float(max(0, 1 - sum(surviving))),
                            unique_upper=float(1 - max(surviving)))
        yield dict(queries=queries, any_positive=float(without_replacement(misses, queries, denominator)),
                   mean_plausible=float(1 + sum(surviving)), **float_bounds)


def coherent_query_comparison():
    bank = tuple(permutations(range(LABELS + 1), LABELS))
    partitions = []
    for query in bank:
        observed = defaultdict(float)
        for counts, multiplicity in context_counts():
            outcomes = defaultdict(int)
            for index, binding in enumerate(bank):
                outcomes[binding_outcome(counts, query, binding)] |= 1 << index
            for result, worlds in outcomes.items():
                observed[worlds, result > 0] += multiplicity / LABELS ** WINDOWS
        partitions.append(observed)

    for choice in ('fixed_order', 'first_compatible'):
        states = {((1 << len(bank)) - 1, False): 1.}
        for query_number in range(len(bank)):
            updated = defaultdict(float)
            for (remaining, positive), probability in states.items():
                size = remaining.bit_count()
                if size == 1 and positive:
                    updated[remaining, positive] += probability
                    continue
                query = query_number if choice == 'fixed_order' else (remaining & -remaining).bit_length() - 1
                for (compatible, paid), likelihood in partitions[query].items():
                    posterior = remaining & compatible
                    if posterior:
                        updated[posterior, positive or paid] += probability * likelihood * posterior.bit_count() / size
            if abs(sum(updated.values()) - 1.) > 1e-10:
                raise ValueError('each query must retain the full probability mass')
            states = updated
            if query_number + 1 in (4, 8, 12, 16, 20, 24):
                yield dict(
                    choice=choice, queries=query_number + 1,
                    unique_with_positive=sum(prob for (remaining, positive), prob in states.items()
                                             if remaining.bit_count() == 1 and positive),
                    mean_plausible=sum(prob * remaining.bit_count() for (remaining, _), prob in states.items()),
                )


if __name__ == '__main__':
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument('--output', type=Path, required=True)
    cli.add_argument('--bank-output', type=Path)
    cli.add_argument('--adaptive-output', type=Path)
    args = cli.parse_args()
    write_csv(args.output, list(return_calculation()))
    if args.bank_output:
        write_csv(args.bank_output, list(binding_bank_calculation()))
    if args.adaptive_output:
        write_csv(args.adaptive_output, list(coherent_query_comparison()))
