"""Measure how randomized logs can falsify an omitted terminal interaction."""

import argparse
from itertools import product
from math import ceil, comb, log, sqrt
from pathlib import Path

import numpy as np

from confirmatory.study import write_csv


STEP, JOINT, ISOLATED = ARMS = 'per_decision', 'joint_contexts', 'one_context_only'
HORIZONS, BUDGETS = (16, 64, 128, 256), (24, 72, 256, 1024)
INTERACTION, MAIN, ALPHA = .60, .05, .05
CANDIDATE, REFERENCE = (.5, .5), (.5, -.5)


def mean_payoff(activation, world):
    first, second = activation[..., 0], activation[..., 1]
    return .5 + MAIN * second + world * INTERACTION * first * second


def actions(rng, horizon, shape, arm):
    if arm == STEP:
        return (2. * rng.binomial(horizon // 2, .5, size=shape) - horizon // 2) / horizon
    activation = rng.integers(0, 2, size=shape) - .5
    if arm == ISOLATED:
        active = rng.integers(0, 2, size=shape[:-1])
        activation *= np.eye(2)[active]
    return activation


def exact_information(horizon, arm):
    if arm == STEP:
        count = horizon // 2
        axis = (2. * np.arange(count + 1) - count) / horizon
        probs = np.asarray([comb(count, k) / 2 ** count for k in range(count + 1)])
        activations = np.stack(np.meshgrid(axis, axis, indexing='ij'), axis=-1).reshape(-1, 2)
        masses = np.outer(probs, probs).ravel()
    else:
        catalogue = ((-.5, 0.), (.5, 0.), (0., -.5), (0., .5)) if arm == ISOLATED else tuple(product((-.5, .5), repeat=2))
        activations = np.asarray(catalogue)
        masses = np.full(len(activations), 1. / len(activations))
    plus, minus = (mean_payoff(activations, world) for world in (1, -1))
    divergence = plus * np.log(plus / minus) + (1. - plus) * np.log((1. - plus) / (1. - minus))
    interaction_information = masses @ (activations[:, 0] * activations[:, 1]) ** 2
    main_information = masses @ (activations ** 2).sum(axis=1)
    return float(masses @ divergence), float(interaction_information), float(main_information)


def evaluate(arm, horizon, resets, *, draws):
    seed = np.random.SeedSequence((2278300, HORIZONS.index(horizon), BUDGETS.index(resets)))
    randomization, terminal = (np.random.default_rng(part) for part in seed.spawn(2))
    observed = actions(randomization, horizon, (draws, resets, 2), arm)
    uniform = terminal.random((draws, resets))
    plus, minus = (mean_payoff(observed, world) for world in (1, -1))
    positive = np.log(plus / minus)
    negative = np.log((1. - plus) / (1. - minus))
    releases = [(np.where(uniform < mean, positive, negative).sum(axis=1) >= log(1. / ALPHA)).mean()
                for mean in (plus, minus)]
    kl, interaction, main = exact_information(horizon, arm)
    reset_bound = ceil(2. * (.80 - ALPHA) ** 2 / kl) if kl > 0. else None
    candidate, reference = np.asarray(CANDIDATE), np.asarray(REFERENCE)
    gains = [mean_payoff(candidate, world) - mean_payoff(reference, world) for world in (1, -1)]
    return dict(assignment=arm, horizon=horizon, fitting_resets=resets, draws=draws, kl_per_reset=kl,
                interaction_moment=interaction, trace_main=main, true_release=releases[0], false_release=releases[1],
                positive_gain=gains[0], negative_gain=gains[1],
                power_upper_at_5_false_release=min(1., ALPHA + sqrt(resets * max(0., kl) / 2.)),
                resets_lower_for_80_power=reset_bound)


if __name__ == '__main__':
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument('--draws', type=int, default=4096)
    cli.add_argument('--output', type=Path, required=True)
    args = cli.parse_args()
    rows = [evaluate(arm, horizon, resets, draws=args.draws) for arm, horizon, resets in product(ARMS, HORIZONS, BUDGETS)]
    write_csv(args.output, rows)
