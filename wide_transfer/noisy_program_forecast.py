"""Measure how noisy terminal observations change a complete-program forecast."""

import argparse
from itertools import product
from math import comb
from pathlib import Path
from statistics import mean

import numpy as np

from confirmatory.study import write_csv
from wide_transfer import commitment_slot_return_density as disclosed


LAWS = 'stationary', 'dynamics', 'objective'
NOISE = 0., .2, .5, 1.
FIT_COUNTS = 12, 48, 192
REPEATS = 1, 2, 4


def ranking(values, context_weight, noise, repeats):
    """Rank proposal means with the complete-program replay tie rule."""
    count = len(values)
    hits = np.arange(repeats + 1)
    observed = (1. - noise) * values[:, None] + noise * hits / repeats
    multiplicities = np.asarray([comb(repeats, int(k)) for k in hits])
    masses = multiplicities * values[:, None] ** hits * (1. - values[:, None]) ** (repeats - hits)
    masses *= context_weight / count
    true = np.broadcast_to(values[:, None], observed.shape)
    programs = np.broadcast_to(np.arange(count)[:, None], observed.shape)
    ranks = np.lexsort((programs.ravel(), observed.ravel()))
    return observed.ravel()[ranks], true.ravel()[ranks], masses.ravel()[ranks]


def evaluate_context(ordered, count, context_weight):
    observed, true, masses = ordered
    cumulative = 1. - context_weight + np.cumsum(masses)
    cumulative[-1] = 1.
    winners = np.diff(np.r_[1. - context_weight, cumulative] ** count)
    eligible = observed > 0.
    return float(winners @ observed), float(winners[eligible] @ true[eligible])


def report():
    for (family, task), law in product(disclosed.TASKS.items(), LAWS):
        contexts = tuple(np.asarray(disclosed.terminal_values(task, profile, law == 'dynamics', law == 'objective'))
                         for profile in task.profile_support)
        weight = 1. / len(contexts)
        for noise, repeats in product(NOISE, REPEATS):
            ordered = [ranking(values, weight, noise, repeats) for values in contexts]
            for budget in FIT_COUNTS:
                count = budget // repeats
                scored = [evaluate_context(ranks, count, weight) for ranks in ordered]
                proposal, actual = (mean(group) for group in zip(*scored, strict=True))
                reference = mean(disclosed.curve(values, weight, count) for values in contexts)
                yield dict(family=family, law=law, noise=noise, programs=count, resets=budget, repeats=repeats, fit_value=proposal,
                           independent_expected_value=actual, optimism=proposal - actual,
                           noiseless_expected_value=reference, selection_cost=reference - actual)


if __name__ == '__main__':
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument('--output', type=Path, required=True)
    write_csv(cli.parse_args().output, list(report()))
