"""Choose protected evidence for a policy contrast in a finite model class."""

import argparse
from itertools import combinations_with_replacement, product
from pathlib import Path

import numpy as np

from confirmatory.study import write_csv


UNIFORM, GLOBAL, SINGLE, PAIRED = ARMS = ('uniform', 'model_information', 'decision_information',
                                         'paired_decision_information')
DESIGNS, EXTRAS, BUDGETS = ('direct', 'masked', 'aliased'), (2, 5), (8, 16, 24)
ALPHA = .05


def emissions(design, extras):
    states = np.asarray(tuple(product((-1., 1.), repeat=extras + 2)))
    sign, binding = states[:, 0], states[:, 1]
    target = {'direct': sign, 'masked': sign * binding, 'aliased': binding}[design]
    fallback = 0. * sign if design == 'aliased' else sign
    probabilities = np.column_stack((.5 + .36 * target, .5 + .33 * binding, .5 + .055 * fallback,
                                    .5 + .42 * states[:, 2:]))
    return sign > 0, probabilities


def entropy_term(probability):
    return -probability * np.log(np.maximum(probability, 1e-16))


def decision_information(weights, favorable, outcomes):
    shape = outcomes.shape
    flattened = outcomes.reshape(weights.shape[1], -1)
    positive = (weights[:, favorable] @ flattened[favorable]).reshape((weights.shape[0], *shape[1:]))
    negative = (weights[:, ~favorable] @ flattened[~favorable]).reshape((weights.shape[0], *shape[1:]))
    entropy = (entropy_term(positive) + entropy_term(negative) - entropy_term(positive + negative)).sum(axis=-1)
    return -entropy


def propose(weights, favorable, probabilities, arm, available):
    if arm == GLOBAL:
        predicted = weights @ probabilities
        return np.argmax(entropy_term(predicted) + entropy_term(1. - predicted) - weights @ available, axis=1)
    if arm == SINGLE:
        return np.argmax(decision_information(weights, favorable, available), axis=1)
    choices, pair_outcomes, single_outcomes = available
    scored = decision_information(weights, favorable, pair_outcomes)
    selected = choices[np.argmax(scored, axis=1)]
    immediate = np.take_along_axis(decision_information(weights, favorable, single_outcomes), selected, axis=1)
    return np.take_along_axis(selected, np.argmax(immediate, axis=1, keepdims=True), axis=1).ravel()


def outcomes_for(probabilities, arm):
    if arm == GLOBAL:
        return entropy_term(probabilities) + entropy_term(1. - probabilities)
    single = np.stack((probabilities, 1. - probabilities), axis=-1)
    if arm == SINGLE:
        return single
    pairs = np.asarray(tuple(combinations_with_replacement(range(probabilities.shape[1]), 2)))
    first, second = probabilities[:, pairs[:, 0]], probabilities[:, pairs[:, 1]]
    outcomes = np.stack((first * second, first * (1. - second), (1. - first) * second,
                         (1. - first) * (1. - second)), axis=-1)
    return pairs, outcomes, single


def evaluate(design, extras, *, draws):
    favorable, probs = emissions(design, extras)
    models, probes = probs.shape
    seed = np.random.default_rng(2278400 + 100 * DESIGNS.index(design) + extras)
    world = seed.integers(0, models, draws)
    draws_good = favorable[world]
    receipts = seed.random((max(BUDGETS), draws))
    assignments = seed.integers(0, probes, (max(BUDGETS), draws))
    for arm in ARMS:
        available = outcomes_for(probs, arm)
        weights = np.full((draws, models), 1. / models)
        release = np.zeros(draws, dtype=int)
        relevant = np.zeros(draws, dtype=int)
        for step in range(max(BUDGETS)):
            if arm == UNIFORM:
                query = assignments[step]
            else:
                query = propose(weights, favorable, probs, arm, available)
            relevant += (query < 3) & (release == 0)
            observed = receipts[step] < probs[world, query]
            likelihoods = probs[:, query].T
            weights *= np.where(observed[:, None], likelihoods, 1. - likelihoods)
            weights /= weights.sum(axis=1, keepdims=True)
            surviving_bad = (weights[:, ~favorable] * models >= ALPHA).any(axis=1)
            release[(release == 0) & ~surviving_bad] = step + 1
            if step + 1 in BUDGETS:
                admitted = release > 0
                true = admitted & draws_good
                false = admitted & ~draws_good
                yield dict(design=design, nuisance_bits=extras, arm=arm, allowance=step + 1, draws=draws,
                           true_release=true.sum() / draws_good.sum(), false_release=false.sum() / (~draws_good).sum(),
                           relevant_queries=relevant.mean(),
                           mean_probe_count=np.where(admitted, release, step + 1).mean(),
                           harm_given_release=false.sum() / admitted.sum() if admitted.any() else None)


if __name__ == '__main__':
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument('--draws', type=int, default=1024)
    cli.add_argument('--output', type=Path, required=True)
    args = cli.parse_args()
    rows = [row for design, extras in product(DESIGNS, EXTRAS) for row in evaluate(design, extras, draws=args.draws)]
    write_csv(args.output, rows)
