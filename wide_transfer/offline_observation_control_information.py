"""Compute information about sensor value from coherent and independent protected assignments."""

import argparse
from functools import lru_cache
from itertools import product
from math import exp, isclose
from pathlib import Path

import numpy as np
from scipy.special import gammaln, rel_entr
from scipy.stats import binom

from confirmatory.study import write_csv


SIZES, ACCURACY_GAINS = (1, 4, 16, 32, 64), (.10, .20)
DESIGNS = 'independent', 'keep_sensor', 'keep_response', 'keep_both'
ALPHA = .05


def patterns(size, design):
    if design == 'independent':
        log_factorial = gammaln(np.arange(size + 1) + 1)
        base = log_factorial[size] - size * np.log(4.)
        for a in range(size + 1):
            for b in range(size + 1 - a):
                for c in range(size + 1 - a - b):
                    counts = a, b, c, size - a - b - c
                    yield counts, exp(base - sum(log_factorial[value] for value in counts))
    elif design == 'keep_both':
        for cell in range(4):
            yield tuple(size if place == cell else 0 for place in range(4)), .25
    else:
        active = ((0, 1), (2, 3)) if design == 'keep_sensor' else ((0, 2), (1, 3))
        probabilities = binom.pmf(np.arange(size + 1), size, .5)
        for first, second in active:
            for positive, probability in enumerate(probabilities):
                counts = [0] * 4
                counts[first], counts[second] = positive, size - positive
                yield tuple(counts), .5 * float(probability)


def laws(size, accuracy, design):
    @lru_cache(maxsize=None)
    def payoff(follows, opposes):
        groups = (follows, opposes, size - follows - opposes)
        parts = [binom.pmf(np.arange(cases + 1), cases, rate)
                 for cases, rate in zip(groups, (.5 + accuracy, .5 - accuracy, .5), strict=True)]
        return np.convolve(np.convolve(parts[0], parts[1]), parts[2])

    data_a, data_b = [], []
    for (a, b, c, d), weight in patterns(size, design):
        data_a.append(weight * payoff(a, b))
        data_b.append(weight * payoff(c, d))
    active, reference = np.concatenate(data_a), np.concatenate(data_b)
    if not all(isclose(float(outcomes.sum()), 1., abs_tol=1.e-12) for outcomes in (active, reference)):
        raise ValueError('the logged action assignments and payoffs must account for all probability')
    return active, reference


def power(alternative, null, alpha):
    order = np.argsort(-alternative / null, kind='stable')
    active = alternative[order]
    reference = null[order]
    cumulative = reference.cumsum()
    boundary = int(np.searchsorted(cumulative, alpha))
    previous = cumulative[boundary - 1] if boundary else 0.
    fraction = (alpha - previous) / reference[boundary]
    return float(active[:boundary].sum() + fraction * active[boundary])


def calculate(size, accuracy, design):
    alternative, null = laws(size, accuracy, design)
    terminal_kl = float(rel_entr(alternative, null).sum())
    outcome_a = np.asarray((.5 + accuracy, .5 - accuracy))
    outcome_b = np.asarray((.5, .5))
    feedback_kl = size * float((rel_entr(outcome_a, outcome_b).sum() + rel_entr(outcome_b, outcome_a).sum()) / 2)
    if terminal_kl > feedback_kl + 1.e-10 or design == 'keep_both' and not isclose(
            terminal_kl, feedback_kl, abs_tol=1.e-10):
        raise ValueError('total reward cannot convey more information than the complete decision-level rewards')
    return dict(decisions=size, sensor_accuracy=.5 + accuracy, design=design, terminal_kl=terminal_kl,
                decision_feedback_kl=feedback_kl, retained_information=terminal_kl / feedback_kl,
                for_one_episode_power=power(alternative, null, ALPHA))


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output', required=True, type=Path)
    args = parser.parse_args()
    rows = [calculate(size, accuracy, design) for size, accuracy, design in product(SIZES, ACCURACY_GAINS, DESIGNS)]
    write_csv(args.output, rows)
