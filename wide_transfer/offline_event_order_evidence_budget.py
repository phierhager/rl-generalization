"""Size exact local evidence for an omitted cancellation's oracle-value bound."""

import argparse
from pathlib import Path

import numpy as np
from scipy.optimize import brentq
from scipy.stats import binom

from confirmatory.study import write_csv


WINDOWS = 8
ALPHA = .00005
POWER = .95
NOMINAL, CHANGED = .045, .12


def gain_bound(rate):
    return (1-rate) ** (WINDOWS-1) * (1+(WINDOWS-2)*rate)


def budgets():
    resets = np.arange(1, 10001)
    reports = resets * WINDOWS
    for target in (.8, .9):
        limit = brentq(lambda rate: gain_bound(rate) - target, 0., 1.)
        upper_cut = binom.ppf(ALPHA, reports, limit).astype(int)
        upper_cut -= binom.cdf(upper_cut, reports, limit) > ALPHA
        lower_cut = binom.isf(ALPHA, reports, limit).astype(int)
        lower_cut += binom.sf(lower_cut, reports, limit) > ALPHA
        for name, powers in (('certify nominal gain', binom.cdf(upper_cut, reports, NOMINAL)),
                             ('detect insufficient gain after change', binom.sf(lower_cut, reports, CHANGED))):
            reaches = np.flatnonzero(powers >= POWER)
            if not len(reaches):
                raise ValueError('extend the registered calculation range to cover the requested power')
            first = reaches[0]
            yield dict(target=target, decision=name, maximum_omission_rate=limit,
                       power_with_16_resets=float(powers[15]), minimum_resets=int(resets[first]),
                       minimum_reports=int(reports[first]), achieved_power=float(powers[first]))


if __name__ == '__main__':
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument('--output', type=Path, required=True)
    args = cli.parse_args()
    write_csv(args.output, list(budgets()))
