"""Compare safe probe scopes for identifying a gain beyond the logged displacement."""

import argparse
from fractions import Fraction
from itertools import product
from math import ceil, log
from pathlib import Path

import numpy as np
from scipy.stats import binom

from confirmatory.study import write_csv


HORIZONS, BUDGETS = (16, 32, 64), (128, 512, 2048, 8192)
CAPS, LOGGED = (Fraction(1, 2), Fraction(3, 4)), (0, Fraction(1, 4), Fraction(1, 2))
ALPHA, POWER = .05, .80


def mean_return(displacement, adverse=False):
    q = displacement
    ordinary = Fraction(36, 100) + Fraction(23, 100) * q + Fraction(12, 100) * q ** 2
    omitted = Fraction(13, 10) * q * (q - Fraction(1, 4)) * (q - Fraction(1, 2))
    return ordinary - omitted if adverse else ordinary


def measurements(displacement):
    benign, adverse = (float(mean_return(displacement, world)) for world in (False, True))
    return benign, adverse


def divergence(p, q):
    return p * log(p / q) + (1. - p) * log((1. - p) / (1. - q))


def power(displacement, resets):
    benign, adverse = measurements(displacement)
    count = np.arange(resets + 1)
    ratios = count * log(benign / adverse) + (resets - count) * log((1. - benign) / (1. - adverse))
    accepted = count[ratios >= log(1. / ALPHA)]
    return tuple(float(binom.pmf(accepted, resets, probability).sum()) for probability in (benign, adverse))


def evaluate(horizon, scope):
    choices = [Fraction(count, horizon) for count in range(1, int(scope * horizon) + 1)]
    if any(mean_return(choice, world) < mean_return(0, world) for choice in choices for world in (False, True)):
        raise ValueError('the comparison requires baseline-respecting probes throughout the declared scope')
    def information(choice):
        benign, adverse = measurements(choice)
        return min(divergence(benign, adverse), divergence(adverse, benign))

    best = max(choices, key=information)
    for mode, displacement in (('scope_boundary', scope), ('largest_minimum_kl', best)):
        benign, adverse = measurements(displacement)
        kl = divergence(benign, adverse)
        required = ceil(2. * (POWER - ALPHA) ** 2 / kl) if kl else None
        for resets in BUDGETS:
            accepted, false_release = power(displacement, resets)
            yield dict(horizon=horizon, scope=float(scope), probe=mode, displacement=float(displacement),
                       resets=resets, benign_return=benign, adverse_return=adverse, divergence=kl,
                       required_resets_lower=required, true_release=accepted, false_release=false_release)


if __name__ == '__main__':
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument('--output', type=Path, required=True)
    args = cli.parse_args()
    if any(mean_return(q) != mean_return(q, True) for q in LOGGED):
        raise ValueError('the logged displacement support must coincide exactly')
    rows = [row for horizon, scope in product(HORIZONS, CAPS) for row in evaluate(horizon, scope)]
    write_csv(args.output, rows)
