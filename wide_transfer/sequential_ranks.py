"""Sequential rank evidence for a fixed scalar score under a stable law."""

from bisect import bisect_right, insort
from math import sqrt
from random import Random


class SequentialRanks:
    def __init__(self, seed, calibration):
        self.rng = Random(seed)
        self.sorted = sorted((value, self.rng.random()) for value in calibration)
        self.looks, self.active = 0, 0.0

    def observe(self, value):
        entry = value, self.rng.random()
        higher = len(self.sorted) - bisect_right(self.sorted, entry)
        insort(self.sorted, entry)
        upper_tail = (higher + self.rng.random()) / len(self.sorted)
        self.looks += 1
        weight = 1 / (self.looks * (self.looks + 1))
        self.active = (self.active + weight) / (2 * sqrt(max(1e-12, upper_tail)))
        return self.active + 1 / (self.looks + 1)
