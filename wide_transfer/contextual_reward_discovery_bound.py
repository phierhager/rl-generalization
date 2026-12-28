"""Count rare optimal returns separately from deployment over random public contexts."""

import argparse
from math import expm1, log1p
from pathlib import Path

from scipy.stats import binom

from confirmatory.study import write_csv


def optimal_selection(contexts, alternatives, resets):
    """Bayes success with a uniform independent winner and adaptive distinct trials."""
    if (type(contexts) is not int or type(alternatives) is not int or min(contexts, alternatives) < 1
            or type(resets) is not int or resets < 0):
        raise ValueError('use positive integer context and alternative counts and a nonnegative reset count')
    counts = range(min(resets, alternatives - 2) + 1)
    mass = binom.pmf(counts, resets, 1. / contexts)
    missed = sum(weight * (1. - (visits + 1) / alternatives) for visits, weight in zip(counts, mass, strict=True))
    return 1. - missed


def required_resets(contexts, alternatives, target, ordinary_gain):
    if not 0. <= target < 1. or not 0. <= ordinary_gain <= 1.:
        raise ValueError('provide normalized gains and a target below one')
    low, high = -1, 1
    while ordinary_gain + (1. - ordinary_gain) * optimal_selection(contexts, alternatives, high) < target:
        high *= 2
    while high > low + 1:
        middle = (low + high) // 2
        gain = ordinary_gain + (1. - ordinary_gain) * optimal_selection(contexts, alternatives, middle)
        if gain < target:
            low = middle
        else:
            high = middle
    return high


def study():
    ordinary = .25
    for family, contexts, choices, resets in (('capture_scale', 96, 15, 236), ('investment_scale', 64, 243, 188),
                                             ('shared_capture_winner', 1, 15, 236),
                                             ('shared_investment_winner', 1, 243, 188)):
        winner = optimal_selection(contexts, choices, resets)
        yield dict(case=family, contexts=contexts, alternatives=choices, protected_resets=resets,
                   chance_uniform_exploration_sees_winner=-expm1(resets * log1p(-1. / choices)),
                   optimal_terminal_accuracy=winner, ordinary_gain=ordinary,
                   maximum_mean_relative_gain=ordinary + (1. - ordinary) * winner,
                   resets_to_80=required_resets(contexts, choices, .80, ordinary),
                   resets_to_90=required_resets(contexts, choices, .90, ordinary))


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output', type=Path, required=True)
    write_csv(parser.parse_args().output, list(study()))
