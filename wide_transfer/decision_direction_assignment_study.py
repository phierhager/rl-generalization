"""Measure which terminal-return contrasts different randomized logs identify."""

import argparse
from itertools import product
from pathlib import Path

import numpy as np

from confirmatory.study import write_csv


STEP, CONTEXT, EPISODE = ARMS = 'per_decision', 'per_context', 'per_episode'
DIRECTIONS = {'both_contexts': (1., 1.), 'opposing_contexts': (1., -1.),
              'first_context': (1., 0.), 'second_context': (0., 1.)}
HORIZONS, FRACTIONS, BUDGETS = (16, 64, 128), (.125, .25, .50), (24, 72)
PENALTY, EFFECT, NOISE = .015, .20, .11


def signed_counts(assignments, counts, arm):
    if arm == STEP:
        return 2 * assignments.binomial(counts, .5) - counts
    shape = counts.shape if arm == CONTEXT else (*counts.shape[:-1], 1)
    return counts * (2 * assignments.integers(0, 2, size=shape) - 1)


def evaluate(horizon, frequency, varying, budget, *, draws):
    seed = np.random.SeedSequence((2278200, horizon, int(8 * frequency), int(varying), budget))
    context_rng, payoff_rng, *randomization = [np.random.default_rng(part) for part in seed.spawn(5)]
    counts = context_rng.binomial(horizon, frequency, size=(draws, budget)) if varying else np.full(
        (draws, budget), int(horizon * frequency))
    occupancy = np.stack((horizon - counts, counts), axis=-1)
    effects = EFFECT * (2 * payoff_rng.integers(0, 2, size=(draws, 2, 1)) - 1)
    errors = NOISE * (2 * payoff_rng.integers(0, 2, size=(draws, budget, 1)) - 1)
    identity = np.eye(2)
    for arm, assignments in zip(ARMS, randomization, strict=True):
        matrix = signed_counts(assignments, occupancy, arm) / horizon
        gram = matrix.transpose(0, 2, 1) @ matrix
        inverse = np.linalg.inv(gram + PENALTY * identity)
        observed = matrix @ effects + errors
        fitted = inverse @ matrix.transpose(0, 2, 1) @ observed
        bias = PENALTY ** 2 * EFFECT ** 2 * inverse @ inverse
        variance = NOISE ** 2 * inverse @ gram @ inverse
        energies = np.trace(gram, axis1=1, axis2=2)
        rank = np.linalg.matrix_rank(gram)
        for name, direction in DIRECTIONS.items():
            delta = np.asarray(direction)
            projected_error = (delta @ (fitted - effects)).ravel()
            risk = delta @ (bias + variance) @ delta
            yield dict(horizon=horizon, rare_frequency=frequency, varying_counts=varying, fit_resets=budget,
                       assignment=arm, direction=name, direction_norm=delta @ delta,
                       draws=draws, mean_trace=energies.mean(), rank_deficient=np.count_nonzero(rank < 2),
                       squared_error=(projected_error ** 2).mean(), predicted_error=risk.mean())


def calibrate(rows):
    train = [row for row in rows if row['horizon'] != max(HORIZONS)]
    design = np.array([(1., np.log(row['mean_trace'])) for row in train])
    response = np.array([np.log(row['squared_error'] / row['direction_norm']) for row in train])
    intercept, slope = np.linalg.lstsq(design, response, rcond=None)[0]
    return [dict(row, trace_forecast=row['direction_norm'] * np.exp(intercept + slope * np.log(row['mean_trace'])))
            for row in rows]


if __name__ == '__main__':
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument('--draws', type=int, default=2048)
    cli.add_argument('--output', type=Path, required=True)
    args = cli.parse_args()
    cells = product(HORIZONS, FRACTIONS, (False, True), BUDGETS)
    scientific = [row for cell in cells for row in evaluate(*cell, draws=args.draws)]
    write_csv(args.output, calibrate(scientific))
