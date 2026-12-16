"""Detect a material change in paired returns with a fixed reference sample."""

from functools import cache
from math import comb
from random import Random


@cache
def rank_counts(size, chosen):
    counts = [dict() for _ in range(chosen+1)]
    counts[0][0] = 1
    for rank in range(size):
        for count in range(min(chosen, rank+1), 0, -1):
            for previous, multiplicity in counts[count-1].items():
                total = previous+rank
                counts[count][total] = counts[count].get(total, 0)+multiplicity
    return tuple(sorted(counts[-1].items()))


class PairedGainWatch:
    """Test disjoint current blocks against ordinary returns collected after release."""

    def __init__(self, seed, calibration, block, margin, tail, looks):
        if min(calibration, block, looks) < 1 or margin < 0. or not 0. < tail < 1.:
            raise ValueError('choose positive sample sizes, a nonnegative margin and a valid error allocation')
        self.calibration, self.current = [], []
        self.calibration_length, self.block_length = calibration, block
        self.margin, self.threshold = margin, tail/looks
        self.looks, self.limit = 0, looks
        self.rng = Random(seed)

    def observe(self, candidate, reference):
        if self.looks == self.limit:
            return False
        difference, tie = candidate-reference, self.rng.random()
        if len(self.calibration) < self.calibration_length:
            self.calibration.append((difference, tie))
            return False
        self.current.append((difference+self.margin, tie))
        if len(self.current) < self.block_length:
            return False
        pooled = self.calibration+self.current
        order = sorted(range(len(pooled)), key=pooled.__getitem__)
        statistic = sum(rank for rank, index in enumerate(order) if index >= self.calibration_length)
        count = sum(multiplicity for total, multiplicity in rank_counts(len(pooled), self.block_length)
                    if total <= statistic)
        self.current.clear()
        self.looks += 1
        return count/comb(len(pooled), self.block_length) <= self.threshold
