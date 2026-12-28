"""Price finite-sample evidence for a fixed pre-action policy gate."""

import argparse
from functools import cache
from itertools import product
from pathlib import Path

import numpy as np
from scipy.stats import beta, binom

from confirmatory.study import write_csv
from wide_transfer.first_change_safe_frontier import FIXTURES, HARM_CAP, MISSING_MASS


DESIGNS = 'weak_signal', 'separated_signals', 'exclusive_witness', 'shared_safe_context'
COUNTS = 128, 256, 512, 1024, 1536, 2048, 3072, 4096, 6144, 8192
ALPHA, POWER = .00005, .90
READ_COST, FULL_COST = 2, 128


@cache
def exposure_lower(size, tail):
    exposures = np.arange(size + 1)
    result = np.zeros(size + 1)
    result[1:] = beta.ppf(tail, exposures[1:], size - exposures[1:] + 1)
    return result


def critical_count(size, allowed, tail):
    counts, limits = np.broadcast_arrays(size, allowed)
    valid = (limits > 0.) & (counts > 0)
    answers = np.full(counts.shape, -1, dtype=int)
    if np.any(valid):
        n, p = counts[valid], limits[valid]
        critical = binom.ppf(tail, n, p).astype(int)
        answers[valid] = critical - (binom.cdf(critical, n, p) > tail)
    return answers


def power(size, exposure, harm, unknown, tail, conditional):
    counts = np.arange(size + 1)
    maximum = critical_count(size, (HARM_CAP - unknown) / (1 - unknown), tail)
    if conditional:
        lower = exposure_lower(size, tail)
        limits = np.full(size + 1, -1.)
        limits[1:] = HARM_CAP - unknown * (1 - HARM_CAP) / ((1 - unknown) * lower[1:])
        maximum = np.minimum(maximum, critical_count(counts, limits, tail))
    return float(binom.pmf(counts, size, exposure) @ binom.cdf(maximum, counts, harm))


def table():
    for case, unknown, conditional in product(DESIGNS, MISSING_MASS, (False, True)):
        favorable, alternatives = FIXTURES[case]
        adversity = [(signal[0], harm[0]) for signal, harm in alternatives]
        tail = ALPHA / (3 * len(adversity))
        probabilities = [{size: power(size, exposure, risk, unknown, tail, conditional) for size in COUNTS}
                         for exposure, risk in adversity]
        for allocation in product(COUNTS, repeat=len(adversity)):
            passes = float(np.prod([values[size] for values, size in zip(probabilities, allocation, strict=True)]))
            charged = sum(size * (READ_COST + exposure * (FULL_COST - READ_COST))
                          for size, (exposure, _) in zip(allocation, adversity, strict=True))
            yield dict(fixture=case, unknown_mass=unknown, requires_conditional=conditional,
                       allocation='/'.join(map(str, allocation)), equal_allocation=len(set(allocation)) == 1,
                       pass_probability=passes, hits_power=passes >= POWER,
                       expected_full_cost=sum(allocation) * FULL_COST, expected_early_retreat_cost=charged,
                       expected_gain=favorable[0] * passes)


def check_small_case():
    n, exposure, harm, ambiguity, tail = 96, .72, .012, .003, .1
    enumeration = 0.
    for exposed in range(1, n + 1):
        lower = beta.ppf(tail, exposed, n - exposed + 1)
        for losses in range(exposed + 1):
            joints = 1. if losses == n else beta.ppf(1 - tail, losses + 1, n - losses)
            upper = 1. if losses == exposed else beta.ppf(1 - tail, losses + 1, exposed - losses)
            if ((1 - ambiguity) * joints + ambiguity <= HARM_CAP
                    and (1 - ambiguity) * lower * (HARM_CAP - upper) >= ambiguity * (1 - HARM_CAP)):
                enumeration += binom.pmf(exposed, n, exposure) * binom.pmf(losses, exposed, harm)
    with_sample = power(n, exposure, harm, ambiguity, tail, True)
    if not 0. < enumeration < 1. or abs(with_sample - enumeration) > 1e-12:
        raise ValueError('the binomial cutoff must agree with nested exact interval enumeration')


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output', type=Path, required=True)
    args = parser.parse_args()
    check_small_case()
    write_csv(args.output, list(table()))
