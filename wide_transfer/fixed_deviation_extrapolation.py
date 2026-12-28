"""Compare independently tilted and fixed-size policy departures under exact offline evidence."""

import argparse
from itertools import combinations, product
from math import comb, floor, isclose, sqrt
from pathlib import Path

from confirmatory.study import write_csv
from wide_transfer.projected_return_shift import NOMINAL_HEADROOM, unresolved_norm


def inclusion(horizon, mean, order):
    lower = floor(mean)
    weight = mean - lower
    upper = min(horizon, lower + 1)
    return ((1. - weight) * comb(lower, order) + weight * comb(upper, order)) / comb(horizon, order)


def fixed_norm(horizon, mean, resolved=1):
    return sqrt(sum(comb(horizon, order) * inclusion(horizon, mean, order)**2
                    for order in range(resolved + 1, horizon + 1)))


def enumerate_norm(horizon, mean):
    k = floor(mean)
    fractional = mean - k
    sites = [tuple(combinations(range(horizon), size)) for size in (k, min(k+1,horizon))]
    total = 0.
    for trace in product((0, 1), repeat=horizon):
        supported = [sum(all(trace[i] for i in picked) for picked in group) / len(group) for group in sites]
        density = (1. - fractional) * 2**k * supported[0] + fractional * 2**min(k+1,horizon) * supported[1]
        additive = 1. + (mean/horizon) * (2*sum(trace)-horizon)
        total += (density-additive)**2
    return sqrt(total/2**horizon)


def validate():
    for horizon in range(2, 9):
        for count in range(2*horizon + 1):
            mean = count / 2
            if not isclose(enumerate_norm(horizon, mean), fixed_norm(horizon, mean), abs_tol=1e-12):
                raise ValueError('the inclusion-product expression must match the enumerated signed density')


def benchmark():
    for horizon, error in product((4, 8, 16, 32, 64), (.005, .01, .02)):
        for method in ('independent', 'fixed_count'):
            candidates = []
            for index in range(201):
                tilt = index / 200
                norm = unresolved_norm(horizon, tilt) if method == 'independent' else fixed_norm(horizon, horizon*tilt)
                lower = NOMINAL_HEADROOM * tilt - error * norm
                candidates.append((tilt, lower))
            largest = max((tilt for tilt, lower in candidates if lower > 0.), default=0.)
            choice, gain = max(candidates, key=lambda pair: pair[1])
            yield dict(horizon=horizon, residual_rms=error, method=method, largest_positive_tilt=largest,
                       best_tilt=choice, best_gain_lower=gain)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output', type=Path, required=True)
    args = parser.parse_args()
    validate()
    write_csv(args.output, list(benchmark()))
