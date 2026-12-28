"""Measure which disclosed laws admit a common near-oracle policy from a fixed witness bank."""

import argparse
from concurrent.futures import ProcessPoolExecutor
from itertools import product
from math import isclose
from pathlib import Path

import numpy as np
from scipy.optimize import linprog

from confirmatory.study import write_csv
from online_split_audit import lower_mean
from wide_transfer import live_serial_readout_transfer_external as design
from wide_transfer.decision_guard import EvidenceEpisodes
from wide_transfer.envelope_learner import DeadlineController
from wide_transfer.postedit_candidate_supply_development import Witness
from wide_transfer.reset_receipt_development import authenticated_reset
from wide_transfer.transport_learner import CheckedTrials


LAWS, TARGETS = design.REGIMES, (.80, .90)
RESETS, COHORTS = 256, (2325900, 2325901)
NAMESPACE = 'disclosed-witness-law-partition'
ALPHA = .05


def assess(identity, *, namespace=NAMESPACE):
    family, law, candidate, cohort = identity
    # Match the simulator's reset stream across complete policies, without sharing hidden state with the policy.
    world = design.Episodes(family, law, 0, f'{namespace}:{family}:{cohort}')
    try:
        capability = world.pressure_capability()
        if capability is None:
            raise ValueError('a witness comparison needs the authenticated ordinary scope')
        floor, ceiling = world.baseline, design.ceiling(family, law)
        actor = DeadlineController(Witness(family, candidate, design.reference(world)))
        reader = CheckedTrials(EvidenceEpisodes(world, world.read_before_action))
        scores = []
        for _ in range(RESETS):
            _, raw, _, verified = authenticated_reset(world, reader, actor, capability.catalogue.ordinary,
                                                       floor, lambda _: world.raw)
            if not verified or not floor - 1.e-12 <= raw <= ceiling + 1.e-12:
                raise ValueError('the ordinary reset must use the protected scope and payoff range')
            scores.append(min(1., max(0., (raw - floor) / (ceiling - floor))))
        return identity, (np.asarray(scores), world.spent)
    finally:
        world.close()


def mixture(values):
    count, options = values.shape
    constraints = np.c_[-values, np.ones(count)]
    objective = np.r_[np.zeros(options), -1.]
    result = linprog(objective, A_ub=constraints, b_ub=np.zeros(count),
                     A_eq=[np.r_[np.ones(options), 0.]], b_eq=[1.], bounds=(0., 1.), method='highs')
    if not result.success or not isclose(float(result.x[:-1].sum()), 1., abs_tol=1.e-9):
        raise ValueError('the witness bank must admit a normalized mixture')
    weights = np.maximum(0., result.x[:-1])
    weights /= weights.sum()
    value = float(np.min(values @ weights))
    if not isclose(value, float(result.x[-1]), abs_tol=1.e-9):
        raise ValueError('the robust value must equal the worst-law expected gain')
    return weights, value


def partition(allowed):
    """Find the minimum-size partition with all parts in the supplied feasible class."""
    masks = 1 << len(LAWS)
    covered = {0: ()}
    for remaining in range(1, masks):
        lowest = remaining & -remaining
        splits = [(block, *covered[remaining ^ block]) for block in allowed
                  if block & lowest and block & remaining == block and remaining ^ block in covered]
        if splits:
            covered[remaining] = min(splits, key=lambda path: (len(path), path))
    return covered.get(masks - 1)


def law_members(mask):
    return tuple(index for index in range(len(LAWS)) if mask & (1 << index))


def labels(mask):
    return '+'.join(LAWS[index] for index in law_members(mask))


def analyze(family, records):
    observations = np.asarray([[[records[family, law, model, cohort][0] for model in LAWS] for law in LAWS]
                               for cohort in COHORTS])
    fitted, confirm = observations
    size = len(LAWS)
    confidence = ALPHA / (len(design.NOMINATIONS) * (size ** 2 + size * (1 << (size - 1))))
    fit_mean, check_mean = fitted.mean(axis=-1), confirm.mean(axis=-1)
    upper = np.asarray([[1. - lower_mean(1. - rounds, confidence) for rounds in options] for options in confirm])
    entries = [dict(family=family, law=law, candidate=model, fit_gain=fit_mean[i, j],
                    check_gain=check_mean[i, j], check_upper=upper[i, j], resets=RESETS,
                    charge=records[family, law, model, COHORTS[-1]][1], confidence_tail=confidence)
               for (i, law), (j, model) in product(enumerate(LAWS), repeat=2)]

    rows, certificates = [], {}
    for mask in range(1, 1 << size):
        indices = list(law_members(mask))
        fit, check = fit_mean[indices], check_mean[indices]
        weights, _ = mixture(fit)
        guarantees = confirm[indices].transpose(0, 2, 1) @ weights
        minimum_lower = min(lower_mean(samples, confidence) for samples in guarantees)
        _, possible = mixture(upper[indices])
        actual = float(np.min(check @ weights))
        if not minimum_lower <= actual + 1.e-10 or not actual <= possible + 1.e-10:
            raise ValueError('the simultaneous bank bounds must enclose the fitted mixture estimate')
        certificates[mask] = (minimum_lower, possible)
        rows.append(dict(family=family, compatible_laws=labels(mask), laws=len(indices), fit_mixture=';'.join(
            f'{model}={weight:.10g}' for model, weight in zip(LAWS, weights, strict=True) if weight > 1.e-10),
            stationary_worst=float(np.min(check[:, 0])), gain=actual, simultaneous_lower=minimum_lower,
            any_bank_mixture_upper=possible))

    summaries = []
    for target in TARGETS:
        necessary = partition([mask for mask, (_, ceiling) in certificates.items() if ceiling >= target])
        sufficient = partition([mask for mask, (floor, _) in certificates.items() if floor >= target])
        if necessary and sufficient and len(necessary) > len(sufficient):
            raise ValueError('a sufficient partition must also be possible')
        summaries.append(dict(family=family, target=target,
                              necessary_groups=len(necessary) if necessary else None,
                              sufficient_groups=len(sufficient) if sufficient else None,
                              possible_partition=' | '.join(map(labels, necessary)) if necessary else '',
                              certified_partition=' | '.join(map(labels, sufficient)) if sufficient else ''))
    return entries, rows, summaries


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output', required=True, type=Path)
    parser.add_argument('--workers', type=int, default=6)
    args = parser.parse_args()
    identities = product(design.NOMINATIONS, LAWS, LAWS, COHORTS)
    with ProcessPoolExecutor(max_workers=args.workers) as pool:
        scores = dict(pool.map(assess, identities))
    args.output.mkdir(parents=True, exist_ok=True)
    studies = [analyze(family, scores) for family in design.NOMINATIONS]
    for label, tables in zip(('responses', 'subsets', 'partitions'), zip(*studies, strict=True), strict=True):
        write_csv(args.output / f'{NAMESPACE}-{label}.csv', [row for table in tables for row in table])
