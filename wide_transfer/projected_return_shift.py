"""Bound baseline-relative return error from a validated model residual."""

import argparse
from itertools import product
from math import expm1, log1p, sqrt
from pathlib import Path

import numpy as np
from scipy.optimize import minimize
from scipy.stats import binom

from confirmatory.study import write_csv


BASELINE, NOMINAL_HEADROOM = .5, .24


def unresolved_norm(horizon, tilt):
    """Remove the constant and additive command effects from a paired density ratio."""
    square = tilt * tilt
    return sqrt(max(0., expm1(horizon * log1p(square)) - horizon * square))


def residual_gain_lower(horizon, tilt, rms):
    """Use valid dual points for the sharp bounded-payoff relaxation."""
    if tilt == 0.:
        return 0.
    predicted = NOMINAL_HEADROOM * tilt
    if rms == 0.:
        return predicted
    positive = np.arange(horizon + 1)
    factual = binom.pmf(positive, horizon, .5)
    target = binom.pmf(positive, horizon, (1. + tilt) / 2.)
    main = (2 * positive - horizon) / sqrt(horizon)
    fitted = BASELINE + NOMINAL_HEADROOM * main / sqrt(horizon)
    density = target / factual - 1.
    analytic = predicted - rms * unresolved_norm(horizon, tilt)
    initial = (max(.001, unresolved_norm(horizon, tilt) / (2. * rms)), 0., -tilt * sqrt(horizon))

    def dual(parameters):
        weight, mean, slope = parameters
        linear = density + mean + slope * main
        residual = np.clip(-linear / (2 * weight), -fitted, 1. - fitted)
        squares = residual ** 2
        bound = factual @ (linear * residual + weight * squares) - weight * rms ** 2
        gradient = np.asarray((factual @ squares - rms ** 2, factual @ residual, factual @ (main * residual)))
        return -bound, -gradient

    outcome = minimize(dual, initial, jac=True, bounds=((1e-10, None), (None, None), (None, None)),
                       method='L-BFGS-B', options=dict(ftol=1e-13, gtol=1e-10, maxiter=2000))
    # Each finite point with a positive quadratic multiplier is a lower bound,
    # including when the numerical search stops early.
    initial_objective, _ = dual(initial)
    lower = max(analytic, -BASELINE, predicted - initial_objective - 1e-11)
    if np.isfinite(outcome.fun) and outcome.x[0] > 0.:
        lower = max(lower, predicted - outcome.fun - 1e-11)
    return lower


def reversed_full_plan(horizon):
    """Construct a bounded payoff with exact additive effects and zero payoff on the greedy plan."""
    probability = 2. ** -horizon
    remaining = 1. - probability * (horizon + 1)
    if remaining <= 0.:
        raise ValueError('need a horizon with at least one unresolved interaction direction')
    count = np.arange(horizon + 1)
    projected = (count == horizon).astype(float) - probability * (1. + 2 * count - horizon)
    fitted = BASELINE + NOMINAL_HEADROOM * (2 * count - horizon) / horizon
    residual = -(BASELINE + NOMINAL_HEADROOM) * projected / remaining
    game = fitted + residual
    if np.any(game < -1e-12) or np.any(game > 1.):
        raise ValueError('the counterexample violates bounded payouts')
    return game, residual


def study():
    for horizon, rms in product((4, 8, 16, 32, 64), (.005, .01, .02)):
        candidates = []
        for index in range(201):
            tilt = index / 200.
            predicted = NOMINAL_HEADROOM * tilt
            budget = rms * unresolved_norm(horizon, tilt)
            lower = residual_gain_lower(horizon, tilt, rms)
            candidates.append(dict(tilt=tilt, predicted=predicted, residual_budget=budget,
                                   projected_lower=predicted - budget, bounded_lower=lower))
        projected = max((row['tilt'] for row in candidates if row['projected_lower'] > 0.), default=0.)
        bounded = max((row['tilt'] for row in candidates if row['bounded_lower'] > 0.), default=0.)
        best = max(candidates, key=lambda row: row['bounded_lower'])
        greedy = candidates[-1]
        yield dict(horizon=horizon, rms=rms, projected_positive_tilt=projected, bounded_positive_tilt=bounded,
                   best_tilt=best['tilt'], best_gain_lower=best['bounded_lower'],
                   greedy_predicted=greedy['predicted'], greedy_projected_lower=greedy['projected_lower'],
                   greedy_bounded_lower=greedy['bounded_lower'])


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output', type=Path, required=True)
    write_csv(parser.parse_args().output, list(study()))
