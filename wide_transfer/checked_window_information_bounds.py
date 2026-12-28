"""Compute exact decision bounds for memory restrictions in two registered tasks."""

import argparse
from collections import Counter, defaultdict
from fractions import Fraction
from functools import cache
from itertools import combinations, product
from pathlib import Path

from confirmatory.study import write_csv
from wide_transfer.coherent_window_transfer_external_tasks import IrreversibleRank, PhaseOrder


def phase_rows():
    histories = [(first, (first + first_slip) % 3, (first + first_slip + second_slip) % 3)
                 for first, first_slip, second_slip in product(range(3), (1, 2), (1, 2))]
    representations = {
        'final_phase': lambda values: values[-1:],
        'last_two_phases': lambda values: values[1:],
        'first_and_last_phases': lambda values: (values[0], values[-1]),
        'unordered_phase_values': lambda values: tuple(sorted(values)),
        'ordered_phase_values': tuple,
    }
    for revised in (False, True):
        for label, encode in representations.items():
            groups = defaultdict(Counter)
            for history in histories:
                groups[encode(history)][PhaseOrder.outcome(history, revised)] += 1
            maximum = sum(max(counts.values()) for counts in groups.values())
            bound = Fraction(maximum, len(histories))
            yield dict(task='phase_slip_order', law='objective' if revised else 'stationary',
                       representation=label, worlds=len(histories), information_cells=len(groups),
                       commitment_upper=float(bound), raw_gain_upper=float(bound), exact_gain=str(bound))


OFFERS, LOT = tuple(range(7)), 4


@cache
def completions(required):
    other = tuple(value for value in OFFERS if value not in required)
    return tuple(tuple(sorted((*required, *tail))) for tail in combinations(other, LOT - len(required)))


@cache
def stopping_probability(seen, rank, preview=()):
    possible = completions(tuple(sorted(set(seen) | set(preview))))
    immediate = Fraction(sum(sample[rank] == seen[-1] for sample in possible), len(possible)) if seen else Fraction(0)
    if len(seen) == LOT:
        return immediate
    counts = Counter(value for sample in possible for value in sample if value not in seen)
    defer = sum(Fraction(count, counts.total()) * stopping_probability((*seen, value), rank, preview)
                for value, count in counts.items())
    return max(immediate, defer)


def rank_rows():
    results = [stopping_probability((), rank) for rank in range(LOT)]
    for rank, result in enumerate(results, 1):
        yield dict(task='irrevocable_rank_selection', law='stationary', representation=f'offers_without_preview_rank_{rank}',
                   commitment_upper=float(result))
    for size in range(LOT + 1):
        previews = tuple(combinations(OFFERS, size))
        average = sum(stopping_probability((), rank, preview) for rank, preview in product(range(LOT), previews))
        average /= LOT * len(previews)
        payout = Fraction(84, 100) * average ** IrreversibleRank.groups + Fraction(16, 100) * average
        yield dict(task='irrevocable_rank_selection', law='stationary', representation=f'offer_history_and_{size}_preview_values',
                   commitment_upper=float(average), raw_gain_upper=float(payout), exact_gain=str(payout))


def rank_memory():
    choices = tuple(combinations(OFFERS, LOT))
    single = max(len({preview[rank] for preview in choices}) for rank in range(LOT))
    both = max(len({(preview[rank], preview[LOT - 1 - rank]) for preview in choices}) for rank in range(LOT))
    yield dict(task='irrevocable_rank_selection', law='stationary', representation='known_rank_before_encoding',
               information_cells=single, fixed_bits=(single - 1).bit_length())
    yield dict(task='irrevocable_rank_selection', law='objective', representation='known_rank_either_objective_after_encoding',
               information_cells=both, fixed_bits=(both - 1).bit_length())
    yield dict(task='irrevocable_rank_selection', law='all_ranks', representation='unknown_rank_at_encoding',
               information_cells=len(choices), fixed_bits=(len(choices) - 1).bit_length())


if __name__ == '__main__':
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument('--output', type=Path, required=True)
    args = cli.parse_args()
    write_csv(args.output, [*phase_rows(), *rank_rows(), *rank_memory()])
