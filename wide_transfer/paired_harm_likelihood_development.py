"""Test the candidate harm direction with one joint likelihood and a current reference cap."""

import argparse
from pathlib import Path

import numpy as np
from scipy.special import gammaln, logsumexp, xlogy

from confirmatory.study import write_csv
from wide_transfer import paired_harm_transport_development as prior


SEED = 2310380
SHARED = np.array([True, False, False, True])
NO_NEW = np.array([True, False, True, True])
NO_AVOIDED = np.array([True, True, False, True])
ALL = np.ones(4, dtype=bool)
CANDIDATE = np.array([True, True, False, False])
REFERENCE = np.array([True, False, True, False])


def log_likelihood(counts, probabilities):
    return xlogy(counts, np.maximum(0., probabilities)).sum(axis=1)


def occurrence(probabilities, axis):
    return probabilities[:, axis].sum(axis=1)


def fixed_margin(counts, event, mass):
    probabilities = np.zeros_like(counts, dtype=float)
    for mask, total_mass in ((event, mass), (~event, 1.-mass)):
        entries = counts[:, mask]
        observed = entries.sum(axis=1, keepdims=True)
        conditional = np.divide(entries, observed, out=np.full_like(entries, .5, dtype=float), where=observed > 0)
        probabilities[:, mask] = total_mass*conditional
    return probabilities


def fixed_margins(counts, candidate, reference):
    lower = max(0., candidate + reference - 1.)
    upper = min(candidate, reference)
    low = np.full(len(counts), lower)
    high = np.full(len(counts), upper)

    def probabilities(shared):
        return np.column_stack((shared, candidate-shared, reference-shared, 1.-candidate-reference+shared))

    def derivative(shared):
        reciprocals = counts / np.maximum(probabilities(shared), 1e-300)
        return reciprocals[:, 0] - reciprocals[:, 1] - reciprocals[:, 2] + reciprocals[:, 3]

    for _ in range(48):
        shared = (low+high)/2.
        slope = derivative(shared)
        low, high = np.where(slope >= 0., shared, low), np.where(slope >= 0., high, shared)
    shared = (low+high)/2.
    slope = derivative(shared)
    tangent_slack = np.maximum(slope*(low-shared), slope*(high-shared))
    inside = log_likelihood(counts, probabilities(shared)) + tangent_slack
    return np.maximum.reduce((inside, log_likelihood(counts, probabilities(np.full(len(counts), lower))),
                              log_likelihood(counts, probabilities(np.full(len(counts), upper)))))


def null_likelihood(counts, candidate, reference):
    empirical = counts/counts.sum(axis=1, keepdims=True)
    on_candidate = fixed_margin(counts, CANDIDATE, candidate)
    on_reference = fixed_margin(counts, REFERENCE, reference)
    interior = (occurrence(empirical, CANDIDATE) >= candidate) & (occurrence(empirical, REFERENCE) <= reference)
    allowed = np.maximum.reduce((
        np.where(interior, log_likelihood(counts, empirical), -np.inf),
        np.where(occurrence(on_candidate, REFERENCE) <= reference + 1e-15,
                 log_likelihood(counts, on_candidate), -np.inf),
        np.where(occurrence(on_reference, CANDIDATE) >= candidate - 1e-15,
                 log_likelihood(counts, on_reference), -np.inf),
        fixed_margins(counts, candidate, reference)))
    return allowed


def mixture_component(counts, support, alpha):
    selected = counts[:, support]
    slates = gammaln(selected+alpha).sum(axis=1)-gammaln(selected.sum(axis=1)+sum(alpha))
    normalizer = gammaln(alpha).sum()-gammaln(sum(alpha))
    possible = (counts[:, ~support] == 0).all(axis=1)
    return np.where(possible, slates-normalizer, -np.inf)


def conditional_mixture(counts, cap):
    shared_anchor = min(cap, prior.LIMIT-.005)
    anchored = log_likelihood(counts, np.broadcast_to((shared_anchor, 0., 0., 1.-shared_anchor), counts.shape))
    general = mixture_component(counts, ALL, np.full(4,.5))
    shared = mixture_component(counts, SHARED, np.full(2,.5))
    no_new = mixture_component(counts, NO_NEW, np.full(3,.5))
    no_avoided = mixture_component(counts, NO_AVOIDED, np.full(3,.5))
    components = np.column_stack((anchored, general, shared, no_new, no_avoided))
    return logsumexp(components, axis=1)-np.log(components.shape[1])


def releases(counts, cap):
    alternative = conditional_mixture(counts, cap)
    restricted = null_likelihood(counts, prior.LIMIT, cap)
    return alternative - restricted >= -np.log(prior.TAIL)


def experiment(name, world, random):
    actual_harm = world.shared_harm + world.candidate_only
    risk = world.current_cap
    for rollouts, pairs, data, extra in prior.audits(world, random):
        common, candidate_only, reference_only, _ = data.T
        direct = prior.cp_upper(common+candidate_only+extra, rollouts, prior.TAIL) <= prior.LIMIT
        if risk is None:
            live, signed = direct, direct
        else:
            live = releases(data, risk)
            signed = risk + prior.signed_upper(candidate_only, reference_only, pairs, prior.TAIL) <= prior.LIMIT
        cached = releases(data, world.archived_cap)
        comparisons = (('direct',direct),('signed_with_current_cap',signed),
                       ('joint_likelihood_with_current_cap',live),('joint_likelihood_with_archived_cap',cached))
        for arm, decision in comparisons:
            accepted = int(np.count_nonzero(decision))
            yield dict(world=name, arm=arm, rollouts=rollouts, pairs=pairs, repeats=prior.REPEATS,
                       actual_harm=actual_harm, current_cap=risk, archived_cap=world.archived_cap,
                       accepted=accepted, false_release=accepted if actual_harm > prior.LIMIT else 0)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output', type=Path, required=True)
    args = parser.parse_args()
    random = np.random.default_rng(SEED)
    write_csv(args.output, [row for name, world in prior.WORLDS.items() for row in experiment(name, world, random)])
