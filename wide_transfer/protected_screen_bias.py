"""Quantify false nominations from balanced binary protected comparisons."""

from dataclasses import dataclass

import numpy as np
from scipy.stats import binom


@dataclass(frozen=True)
class NullScreen:
    nomination_probability: float
    mean_nominated_margin: float | None


def binary_null(trials, alternatives, probability, minimum_margin):
    """Use a fixed number of eligible trials and one common noisy reference.

    All complete outcomes are independent Bernoulli variables of equal mean.
    The screen proposes the highest sample mean if its advantage over the
    reference sample mean exceeds the registered margin.
    """
    if (type(trials) is not int or trials < 1 or type(alternatives) is not int or alternatives < 1
            or not 0. <= probability <= 1. or not 0. <= minimum_margin <= 1.):
        raise ValueError('provide fixed positive counts and valid binary probabilities and margins')
    counts = np.arange(trials + 1)
    reference = binom.pmf(counts, trials, probability)
    best = binom.cdf(counts, trials, probability) ** alternatives - binom.cdf(counts - 1, trials, probability) ** alternatives
    margins = (counts[None, :] - counts[:, None]) / trials
    nominated = margins > minimum_margin
    mass = np.outer(reference, best) * nominated
    total = float(mass.sum())
    return NullScreen(total, float((mass * margins).sum() / total) if total else None)
