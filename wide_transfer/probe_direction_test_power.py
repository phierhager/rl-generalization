"""Compute the exact fixed-sample power of the paired sign association check."""

import argparse
from itertools import product
from math import fsum, prod
from pathlib import Path

import numpy as np
from scipy.special import gammaln
from scipy.stats import fisher_exact

from confirmatory.study import write_csv


TAIL = .05 / 4
SIZES = 32, 64, 96, 128, 192, 256
MODELS = {'symmetric': (.946, -.946), 'opposite_lag_directions': (.60, -.96)}
LAGS = 2, 4, 6


def probabilities(eigenvalues, gap):
    return [sum((1. + first * rate) * (1. + second * rate ** gap) for rate in eigenvalues) / 8.
            for first, second in product((-1, 1), repeat=2)]


def combinations(log_factorials, total, chosen):
    return log_factorials[total] - log_factorials[chosen] - log_factorials[total - chosen]


def reject(total, top, left, cells, factorials):
    first = combinations(factorials, left, cells)
    second = combinations(factorials, total - left, top - cells)
    chance = np.exp(first + second - combinations(factorials, total, top))
    ordered = np.sort(chance)
    cumulative = np.concatenate(([0.], np.cumsum(ordered)))
    return cumulative[np.searchsorted(ordered, chance * (1. + 1.e-12), side='right')] <= TAIL


def power(total, models):
    log_factorials = gammaln(np.arange(total + 1) + 1.)
    parameters = np.log(models)
    rejection, weights = np.zeros(len(models)), np.zeros(len(models))
    for row, column in product(range(total + 1), repeat=2):
        boxes = np.arange(max(0, row + column - total), min(row, column) + 1)
        cells = np.column_stack((boxes, row - boxes, column - boxes, total - row - column + boxes))
        coefficients = log_factorials[-1] - log_factorials[cells].sum(axis=1)
        mass = np.exp(cells @ parameters.T + coefficients[:, None])
        admissible = reject(total, row, column, boxes, log_factorials)
        rejection += mass[admissible].sum(axis=0)
        weights += mass.sum(axis=0)
    if not np.allclose(weights, 1., rtol=0., atol=1.e-10):
        raise ValueError('the exact contingency table law must sum to one')
    return rejection


def check():
    total, row, column = 20, 8, 9
    factorials = gammaln(np.arange(total + 1) + 1.)
    counts = np.arange(0, 9)
    expected = [fisher_exact(((n, row - n), (column - n, total - row - column + n))).pvalue <= TAIL
                for n in counts]
    if not np.array_equal(reject(total, row, column, counts, factorials), expected):
        raise ValueError('the exact two-sided rejection region must match the registered Fisher test')


def even_probe_accuracy(eigenvalues, censor=.45, attempts=6):
    """Evaluate the Bayes limit from all even-spaced tapes in the disclosed stress test."""
    times = tuple(2 * index for index in range(attempts))
    scores = []
    for delivered in product((False, True), repeat=attempts):
        visible = [time for time, received in zip(times, delivered, strict=True) if received]
        gaps = [right - left for left, right in zip(visible, visible[1:])]
        likelihoods = []
        for direction in product((-1, 1), repeat=len(gaps)):
            likelihoods.append(.5 * max(
                prod(.5 * (1. + sign * value ** gap) for sign, gap in zip(direction, gaps, strict=True))
                for value in eigenvalues))
        mask_mass = censor ** (attempts - len(visible)) * (1. - censor) ** len(visible)
        scores.append(mask_mass * fsum(likelihoods))
    return fsum(scores)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output', type=Path, required=True)
    args = parser.parse_args()
    check()
    settings = [(name, gap) for name, gap in product(MODELS, LAGS)]
    models = np.asarray([probabilities(MODELS[name], gap) for name, gap in settings])
    output = []
    for count in SIZES:
        for (name, gap), probability in zip(settings, power(count, models), strict=True):
            output.append(dict(condition=name, gap=gap, complete_pairs=count, rejection_probability=float(probability),
                               adjusted_tail=TAIL))
    write_csv(args.output, output)
    for condition, eigenvalues in MODELS.items():
        print(f'{condition} even-probe oracle accuracy {even_probe_accuracy(eigenvalues):.10f}')
