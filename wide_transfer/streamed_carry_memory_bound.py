"""Exact search ceiling when arithmetic decisions forget all earlier digits."""

from fractions import Fraction
from itertools import product

from wide_transfer.public_segment_count_external_tasks import StreamingCarry


INPUTS = tuple(sum(bits) for bits in product((0, 1), repeat=2))
PREDICTIONS = tuple(product((0, 1), repeat=len(INPUTS)))


def extend(frontier, revise):
    """Propagate integer success counts, indexed by the two possible carries."""
    outcomes = set()
    for continuation in frontier:
        for prediction in PREDICTIONS:
            counts = [0, 0]
            for input_sum, incoming in zip(INPUTS, prediction, strict=True):
                outgoing = (input_sum + (incoming ^ revise)) // 2
                counts[incoming] += continuation[outgoing]
            outcomes.add(tuple(counts))
    maximal, best_second = [], -1
    for first, second in sorted(outcomes, reverse=True):
        if second > best_second:
            maximal.append((first, second))
            best_second = second
    return maximal


def probability(places, revise=False):
    frontier = [(1, 1)]
    for _ in range(places):
        frontier = extend(frontier, revise)
    return Fraction(max(first for first, _ in frontier), len(INPUTS) ** places)


if __name__ == '__main__':
    places = StreamingCarry.places
    for law, revise in (('stationary', False), ('dynamics', True)):
        upper = probability(places, revise)
        print(law, places, str(upper), f'{100 * float(upper):.4f}% attainable completion')
