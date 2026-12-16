"""Verify a local policy-gain and harm certificate with a decision-level curvature budget."""

import argparse
from itertools import product
from math import exp, isclose, log, sqrt
from pathlib import Path
from random import Random
from statistics import mean

from confirmatory.study import write_csv
from wide_transfer.study import upper_binomial


TAIL = .05 / 3
HARM_LIMIT, BASE, HAZARD = .05, .52, .08


def bounds(slope, hazard, hazard_slope, mass):
    """Choose the best certified gain step inside either valid harm radius."""
    if slope <= 0. or hazard >= HARM_LIMIT:
        return 0., 0., hazard, 0., 0.
    radial_budget = HARM_LIMIT - hazard
    tv_radius = 2. * radial_budget / sqrt(mass)
    directional_radius = (sqrt(hazard_slope**2 + 2. * mass * radial_budget) - hazard_slope) / mass
    step = min(slope / mass, max(tv_radius, directional_radius))
    gain = step * slope - .5 * mass * step**2
    hazard = min(hazard + .5 * step * sqrt(mass), hazard + step * hazard_slope + .5 * mass * step**2)
    return step, gain, hazard, tv_radius, directional_radius


def population(n, p, reward):
    hazard = HAZARD * p**2
    hazard_slope = 2. * hazard * (1. - p)
    if reward == 'sparse':
        gain = (1. - HAZARD) * p**n
        return gain, n * gain * (1. - p), hazard, hazard_slope
    joint = hazard * (2. + (n - 2) * p) / n
    return (p - joint, p * (1. - p) - hazard_slope * (2. + (n - 2) * p) / n - hazard * (n - 2) * p * (1. - p) / n,
            hazard, hazard_slope)


def outcome(actions, fault, reward):
    damaged = fault and actions[0] and actions[1]
    if reward == 'sparse':
        return float(all(actions) and not damaged), damaged
    return (0. if damaged else mean(actions)), damaged


def fixture():
    """Check expected scores by enumerating independent episodes and the hidden fault."""
    for n, reward in product((2, 3, 5), ('graded', 'sparse')):
        totals = [0.] * 4
        for actions in product((0, 1), repeat=n):
            hits = sum(actions)
            score = hits - n * BASE
            for fault in (False, True):
                return_, harm = outcome(actions, fault, reward)
                weight = BASE**hits * (1. - BASE)**(n - hits) * (HAZARD if fault else 1. - HAZARD)
                for i, moment in enumerate((return_, return_ * score, harm, harm * score)):
                    totals[i] += weight * moment
        if not all(isclose(x, y, abs_tol=1e-12) for x, y in zip(totals, population(n, BASE, reward), strict=True)):
            raise ValueError('explicit episode enumeration must reproduce both directional derivatives')


def estimate(n, reward, samples):
    rng = Random(f'engineering-directional-tilt:{n}:{reward}')
    gains, harms, actual_harm = [], [], 0
    for _ in range(samples):
        actions = tuple(rng.random() < BASE for _ in range(n))
        payoff, harm = outcome(actions, rng.random() < HAZARD, reward)
        score = sum(actions) - n * BASE
        gains.append(payoff * score)
        harms.append(harm * score)
        actual_harm += harm
    curvature = n / 4.
    log_tail = -log(TAIL)
    gap = sqrt(2. * curvature * log_tail / samples) + 2. * (n + sqrt(curvature)) * log_tail / (3. * samples)
    return mean(gains) - gap, upper_binomial(actual_harm, samples, TAIL), mean(harms) + gap


def compare(case):
    n, horizon, reward, samples = case
    start, slope, hazard, hazard_slope = population(n, BASE, reward)
    bound = (slope, hazard, hazard_slope) if not samples else estimate(n, reward, samples)
    step, gain, risk, tv_radius, directional_radius = bounds(*bound, n / 4.)
    p = BASE * exp(step) / (1. - BASE + BASE * exp(step))
    end, _, impairment, _ = population(n, p, reward)
    if not samples and (end - start + 1e-12 < gain or impairment > risk + 1e-12 or risk > HARM_LIMIT + 1e-12):
        raise ValueError('the exact curved return or risk violated a population certificate')
    return dict(reward=reward, decisions=n, horizon=horizon, samples=samples, curvature=n / 4.,
                gain_slope_lower=bound[0], baseline_risk_upper=bound[1], risk_slope_upper=bound[2],
                tv_radius=tv_radius, directional_radius=directional_radius, step=step, certified_gain=gain,
                true_gain=end - start, certified_risk=risk, true_risk=impairment, certified=step > 0.)


if __name__ == '__main__':
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument('--output', type=Path, required=True)
    args = cli.parse_args()
    fixture()
    cases = product((2, 8, 16), (32, 128), ('graded', 'sparse'), (0, 512, 8192))
    write_csv(args.output, [compare(case) for case in cases])
