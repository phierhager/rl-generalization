"""Compare one local certificate with successive certificates at one interaction budget."""

import argparse
from concurrent.futures import ProcessPoolExecutor
from itertools import product
from math import exp, log, sqrt
from pathlib import Path
from statistics import mean

import numpy as np

from confirmatory.study import write_csv
from wide_transfer.deadline_identification_frontier import binary_kl
from wide_transfer.offline_directional_tilt_certificate import HARM_LIMIT, HAZARD, bounds, population
from wide_transfer.study import upper_binomial


BASE, DRAWS = .35, 96
STAGES = 1, 4, 8


def mean_upper(value, count, alpha):
    low, high = value, 1.
    for _ in range(48):
        middle = (low + high) / 2.
        if binary_kl(value, middle) > -log(alpha) / count:
            high = middle
        else:
            low = middle
    return high


def localized_variance(upper, mass):
    return min(mass, 2. * mass * upper * (1. + log(2. / upper))) if upper > 0. else 0.


def observed_bounds(n, reward, p, count, alpha, rng, *, localized=False):
    first = rng.binomial(2, p, count)
    hits = first + rng.binomial(n - 2, p, count)
    harm = (first == 2) & (rng.random(count) < HAZARD)
    score = hits - n * p
    value = (hits == n) * (~harm) if reward == 'sparse' else (hits / n) * (~harm)
    curvature, budget = n / 4., -log(alpha)
    risk = upper_binomial(int(np.sum(harm)), count, alpha)
    payoff_variance, harm_variance = curvature, curvature
    if localized:
        payoff_variance = localized_variance(mean_upper(float(np.mean(value)), count, alpha), curvature)
        harm_variance = localized_variance(risk, curvature)
    correction = 2. * (n + sqrt(curvature)) * budget / (3. * count)
    return (float(np.mean(value * score)) - sqrt(2. * payoff_variance * budget / count) - correction, risk,
            float(np.mean(harm * score)) + sqrt(2. * harm_variance * budget / count) + correction)


def evaluate(case):
    n, reward, budget, stages, localized = case
    if budget % stages:
        raise ValueError('the interaction budget must divide exactly into protected blocks')
    baseline, _, _, _ = population(n, BASE, reward)
    edge = sqrt(HARM_LIMIT / HAZARD)
    frontier, _, _, _ = population(n, edge, reward)
    collected = []
    for draw in range(DRAWS):
        rng = np.random.default_rng(2360000 + 100_000 * n + budget + draw)
        p, total, upper, accepted, highest = BASE, 0., 1., 0, 0.
        for _ in range(stages):
            alpha = .05 / ((4 if localized else 3) * stages)
            slope, observed_upper, upslope = observed_bounds(n, reward, p, budget // stages, alpha, rng, localized=localized)
            step, gain, risk, _, _ = bounds(slope, min(upper, observed_upper), upslope, n / 4.)
            p = p * exp(step) / (1. - p + p * exp(step))
            upper = risk
            total += gain
            accepted += bool(step)
            highest = max(highest, population(n, p, reward)[2])
        outcome, _, actual_risk, _ = population(n, p, reward)
        collected.append(dict(gain=outcome - baseline, envelope=(outcome - baseline) / (frontier - baseline),
                              certified_gain=total, displacement=p - BASE, risk=actual_risk,
                              accepted=accepted, exceeded=highest > HARM_LIMIT + 1e-12))
    return dict(reward=reward, scored_steps=n, draws=DRAWS, logged_episodes=budget, stages=stages, localized_variance=localized,
                approved_histories=sum(row['accepted'] > 0 for row in collected),
                mean_accepted=mean(row['accepted'] for row in collected),
                mean_gain=mean(row['gain'] for row in collected),
                mean_certified_gain=mean(row['certified_gain'] for row in collected),
                oracle_envelope=mean(row['envelope'] for row in collected),
                final_probability_displacement=mean(row['displacement'] for row in collected),
                final_harm=mean(row['risk'] for row in collected),
                ever_exceeded_harm=sum(row['exceeded'] for row in collected))


if __name__ == '__main__':
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument('--output', type=Path, required=True)
    cli.add_argument('--workers', type=int, default=4)
    args = cli.parse_args()
    cases = product((2, 8, 16), ('graded', 'sparse'), (8192, 32768), STAGES, (False, True))
    with ProcessPoolExecutor(max_workers=args.workers) as pool:
        write_csv(args.output, list(pool.map(evaluate, cases)))
