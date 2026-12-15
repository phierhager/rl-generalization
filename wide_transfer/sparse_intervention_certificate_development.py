"""Check frozen sparse-deviation policies against exact gain and harm in a bounded fixture."""

import argparse
from itertools import product
from pathlib import Path

import numpy as np

from confirmatory.study import write_csv
from wide_transfer import sparse_intervention_certificate as certificate


def outcomes(signs):
    a, b, c = signs[:, 0], signs[:, 1], signs[:, 2]
    returns = .5+.13*a+.11*b+.18*c+.03*a*b+.015*a*c-.015*b*c+.025*signs[:, :4].prod(axis=1)
    hazard = .001+.055*(c == 1)+.006*((b == 1) & (c == 1))+.20*np.all(signs == 1, axis=1)
    return returns, hazard


def truth(horizon, schedule):
    def sign(index):
        return float(index in schedule)

    a, b, c = map(sign, range(3))
    gain = .13*a+.11*b+.18*c+.03*a*b+.015*a*c-.015*b*c+.025*a*b*c*sign(3)
    hazard = .001+.055*(1+c)/2+.006*(1+b)*(1+c)/4+.20*2.**(len(schedule)-horizon)
    return gain, hazard


def direct(returns, harm, assignments, degree):
    """Check each complete sparse policy's signed logged weight on the same sample."""
    schedules = tuple(certificate.subsets(range(assignments.shape[1]), degree))
    tail = .05/(2*len(schedules) + 1)
    fallback = certificate.upper_binomial(int(harm.sum()), len(harm), tail)
    results = [((), 0., fallback)]
    for schedule in schedules:
        maximum = 2**len(schedule)
        weight = maximum * np.all(assignments[:, schedule] == 1, axis=1)
        gain, width = certificate.estimate((weight-1)*returns, maximum/2, tail)
        risk, excess = certificate.estimate(weight*harm, maximum/2, tail)
        if gain > width and risk+excess <= .05:
            results.append((schedule, gain-width, risk+excess))
    return max(results, key=lambda row: row[1])


def assess(horizon, samples, degree):
    random = np.random.default_rng(15140+horizon+samples)
    assignments = random.choice((-1, 1), size=(samples, horizon))
    returns, risks = outcomes(assignments)
    harm = random.uniform(0., 1., size=samples) < risks
    observed = certificate.validate(returns, harm, np.full_like(assignments, .5, dtype=float), assignments == 1,
                                    np.full(horizon, .5), degree=degree)
    chosen = certificate.choose(observed)
    factorized = chosen if chosen else ((), 0., observed.base_harm_upper)
    comparisons = (('moment_bounds', factorized), ('direct_sparse_weight', direct(returns, harm, assignments, degree)))
    greedy_gain, greedy_harm = truth(horizon, tuple(range(horizon)))
    for method, (schedule, bound, upper) in comparisons:
        true_gain, true_harm = truth(horizon, schedule)
        yield dict(horizon=horizon, samples=samples, degree=degree, method=method, schedule=','.join(map(str, schedule)),
                   gain_lower=bound, harm_upper=upper, gain=true_gain, harm=true_harm,
                   greedy_gain=greedy_gain, greedy_harm=greedy_harm)


def check_exact_decomposition():
    horizon = 8
    traces = np.asarray(list(product((-1, 1), repeat=horizon)))
    payoff, hazard = outcomes(traces)
    for candidate in certificate.subsets(range(horizon), 3):
        gain, risk = truth(horizon, candidate)
        moments = tuple(certificate.subsets(candidate, len(candidate)))
        shift = sum(traces[:, moment].prod(axis=1) for moment in moments)
        if not (np.isclose(payoff @ shift / len(traces), gain) and np.isclose(hazard @ (1+shift) / len(traces), risk)):
            raise ValueError('the trajectory density expansion must agree with exact conditional evaluation')


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output', type=Path, required=True)
    args = parser.parse_args()
    check_exact_decomposition()
    cases = product((8, 16, 32), (512, 4096, 32768), (1, 2))
    write_csv(args.output, [row for identity in cases for row in assess(*identity)])
