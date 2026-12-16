"""Measure action identifiability across compatible reply encodings and bindings."""

import argparse
from itertools import permutations, product
from math import comb
from pathlib import Path

import numpy as np

from confirmatory.study import write_csv
from wide_transfer.decision_separation import Alternatives, history_frontier


OBSERVED = (1, 2)
LOGGED = ((1, 0, True), (2, 1, False))
BASELINE, RISK = .25, .05


def decode(polarity, pattern):
    latent = polarity ^ pattern
    return latent.bit_length()-1 if latent.bit_count() == 1 else None


def compatible(*, injective):
    bindings = tuple(permutations(range(3))) if injective else tuple(product(range(3), repeat=3))
    for polarity in range(8):
        if any(decode(polarity, pattern) is None for pattern in OBSERVED):
            continue
        for table in bindings:
            if all((table[decode(polarity, pattern)] == action) == success for pattern, action, success in LOGGED):
                yield polarity, table


def decisions():
    for injective in (True, False):
        worlds = tuple(compatible(injective=injective))
        yield dict(
            one_to_one=injective,
            latent_encodings=len({polarity for polarity, _ in worlds}),
            compatible_models=len(worlds),
            actions_for_first=' '.join(map(str, sorted({binding[decode(polarity, OBSERVED[0])]
                                                       for polarity, binding in worlds}))),
            actions_for_second=' '.join(map(str, sorted({binding[decode(polarity, OBSERVED[1])]
                                                        for polarity, binding in worlds}))),
            models_supporting_third=sum(decode(polarity, 4) is not None for polarity, _ in worlds),
        )


def protected_likelihood(queries, reliability):
    """The probe supplies a binary signal about which of two compatible bindings holds."""
    return [[comb(queries, positive)*probability**positive*(1.-probability)**(queries-positive)
             for positive in range(queries+1)] for probability in (reliability, 1.-reliability)]


def budgets():
    gain = [[0., -BASELINE, 1.-BASELINE], [0., 1.-BASELINE, -BASELINE]]
    harm = [[0., 1., 0.], [0., 0., 1.]]
    worlds = Alternatives(gain, harm, [[0., 1., 1.]]*2, [1.-BASELINE]*2)
    for reliability, count in product((.65, .75, .90, 1.), range(17)):
        likelihood = np.asarray(protected_likelihood(count, reliability))
        joint, mixture = history_frontier(worlds, likelihood, risk=RISK)
        unconditional, _ = history_frontier(worlds, likelihood, risk=RISK, conditional=False)
        exposures = np.sum(likelihood*np.sum(mixture[:, 1:], axis=1), axis=1)
        losses = np.sum(likelihood * np.sum(worlds.harm[:, None, :] * mixture[None, :, :], axis=2), axis=1)
        yield dict(quality=reliability, protected_queries=count, joint_safe_oracle_fraction=joint,
                   unconditional_only_fraction=unconditional, worst_unconditional_harm=float(max(losses)),
                   worst_conditional_harm=max((loss/exposure for loss, exposure in zip(losses, exposures, strict=True)
                                              if exposure > 1.e-10), default=None))


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--bindings', type=Path, required=True)
    parser.add_argument('--budgets', type=Path, required=True)
    args = parser.parse_args()
    write_csv(args.bindings, list(decisions()))
    write_csv(args.budgets, list(budgets()))
