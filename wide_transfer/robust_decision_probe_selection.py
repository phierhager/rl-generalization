"""Test a decision-specific certificate under bounded channel misspecification."""

import argparse
from itertools import product
from math import log
from pathlib import Path

import numpy as np

from confirmatory.study import write_csv
from wide_transfer import decision_relevant_probe_selection as probes


POINT, ENVELOPE = ARMS = 'point_likelihood', 'channel_envelope'
MODES = {'alternating_channel_bias': .08, 'harmful_readout_ambiguity': .40}
BUDGETS = 24, 64, 128
NUISANCE_BITS = 3


def observed_probability(mode, step, query, nominal, good, binding):
    if mode == 'alternating_channel_bias':
        return nominal + .06 * np.where((step + query) % 2, 1., -1.)
    distortion = np.where(query == 0, .40 * binding, np.where(query == 2, .11, 0.))
    return nominal + np.where(good, 0., distortion)


def evaluate(mode, *, draws):
    favorable, probabilities = probes.emissions('masked', NUISANCE_BITS)
    binding_values = np.asarray(tuple(product((-1., 1.), repeat=NUISANCE_BITS + 2)))[:, 1]
    models = len(favorable)
    radius = MODES[mode]
    lower = np.maximum(0., probabilities - radius)
    upper = np.minimum(1., probabilities + radius)
    rng = np.random.default_rng(2279100 + list(MODES).index(mode))
    world = rng.integers(0, models, draws)
    good, binding = favorable[world], binding_values[world]
    noise = rng.random((max(BUDGETS), draws))
    available = probes.outcomes_for(probabilities, probes.PAIRED)
    weights = np.full((draws, models), 1. / models)
    robust_log = np.zeros_like(weights)
    release = {arm: np.zeros(draws, dtype=int) for arm in ARMS}
    for step in range(max(BUDGETS)):
        query = probes.propose(weights, favorable, probabilities, probes.PAIRED, available)
        actual = observed_probability(mode, step, query, probabilities[world, query], good, binding)
        if np.any(actual < lower[world, query]) or np.any(actual > upper[world, query]):
            raise ValueError('the constructed observation law escaped its declared envelope')
        observed = noise[step] < actual
        likelihood = probabilities[:, query].T
        point = np.where(observed[:, None], likelihood, 1. - likelihood)
        mixture = (weights * point).sum(axis=1, keepdims=True)
        worst = np.where(observed[:, None], upper[:, query].T, 1. - lower[:, query].T)
        robust_log += np.log(mixture / worst)
        weights *= point / mixture
        survived = {POINT: (weights[:, ~favorable] * models >= probes.ALPHA).any(axis=1),
                    ENVELOPE: (robust_log[:, ~favorable] <= log(1. / probes.ALPHA)).any(axis=1)}
        for arm, harmful_remain in survived.items():
            first = release[arm]
            first[(first == 0) & ~harmful_remain] = step + 1
            if step + 1 in BUDGETS:
                approved = first > 0
                false = approved & ~good
                yield dict(mode=mode, arm=arm, budget=step+1, envelope_radius=radius, draws=draws,
                           true_release=(approved & good).sum() / good.sum(), false_release=false.sum() / (~good).sum(),
                           harm_given_release=false.sum() / approved.sum() if approved.any() else None)


if __name__ == '__main__':
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument('--draws', type=int, default=2048)
    cli.add_argument('--output', type=Path, required=True)
    args = cli.parse_args()
    write_csv(args.output, [row for mode in MODES for row in evaluate(mode, draws=args.draws)])
