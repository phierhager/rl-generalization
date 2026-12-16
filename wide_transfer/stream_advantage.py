"""Accumulate evidence for loss of baseline-relative gain from several start times."""

import numpy as np
from scipy.special import logsumexp

from online_study.learning import BET_FRACTIONS
from wide_transfer.relative_monitor_transfer import RELATIVE_TAIL


START_EVERY = 32
CHECK_EVERY = 16


class AdvantageStream:
    """Monitor mixtures of nonnegative bets on independent paired differences.

    Each start gets a summable error allowance. Evidence accumulates beyond
    a single fixed block. Under a stable nonnegative candidate advantage the
    raw reference-minus-candidate difference has nonpositive conditional mean.
    """

    def __init__(self):
        self.pairs = 0
        self.total = np.zeros_like(BET_FRACTIONS)
        self.starts = [self.total.copy()]

    def add(self, candidate, reference):
        if not 0 <= candidate <= 1 or not 0 <= reference <= 1:
            raise ValueError("the paired monitor needs bounded candidate and reference returns")
        self.pairs += 1
        self.total += np.log1p(BET_FRACTIONS * (reference - candidate))
        alarm = False
        if self.pairs % CHECK_EVERY == 0:
            starts = np.arange(1, len(self.starts) + 1)
            logs = logsumexp(self.total - np.stack(self.starts), axis=1) - np.log(len(BET_FRACTIONS))
            thresholds = np.log(starts * (starts + 1) / RELATIVE_TAIL)
            alarm = bool(np.any(logs > thresholds))
        if self.pairs % START_EVERY == 0:
            self.starts.append(self.total.copy())
        return alarm
