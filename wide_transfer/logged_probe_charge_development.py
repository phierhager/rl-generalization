"""Measure how much protected probe data is needed to bound decision time."""

import argparse
from concurrent.futures import ProcessPoolExecutor
from functools import lru_cache
from itertools import product
from math import ceil
from pathlib import Path

import numpy as np
from scipy.special import rel_entr

from confirmatory.study import write_csv
from wide_transfer.joint_probe_charge import (CHARGE_LIMIT, bound_from_information, branching_cases,
                                              charge_lower, examples)
from wide_transfer.study import upper_binomial


SEED, PANELS, ERROR = 4865191, 64, .05
RESETS, GAIN_TARGETS = (16, 64, 256, 1024), (.8, .9)


@lru_cache(maxsize=16384)
def interval(successes, resets, entries):
    tail = ERROR / (2 * entries)
    return (1. - upper_binomial(resets - successes, resets, tail), upper_binomial(successes, resets, tail))


def logged_information(counts, resets, price):
    limits = np.asarray([interval(int(count), resets, counts.size) for count in counts.flat])
    lower, upper = limits.reshape((*counts.shape, 2)).transpose(2, 0, 1)
    divergences = []
    for p, q in product((lower, upper), repeat=2):
        p, q = p[:, None], q[None, :]
        divergences.append(rel_entr(p, q) + rel_entr(1. - p, 1. - q))
    upper_rate = np.maximum(0., np.max(divergences, axis=0)) / price
    return lower, upper, upper_rate


def comparison(item):
    index, name, bank, supplied, price = item
    truth, price = np.asarray(supplied), np.asarray(price)
    exact = [charge_lower(bank, truth, price, goal) for goal in GAIN_TARGETS]
    rng = np.random.default_rng(np.random.SeedSequence([SEED, index]))
    for resets in RESETS:
        counts = rng.binomial(resets, truth, size=(PANELS, *truth.shape))
        hits = []
        interval_bounds, nominal_bounds = [], []
        for panel in counts:
            lower, upper, evidence = logged_information(panel, resets, price)
            covers = bool(np.all((lower <= truth) & (truth <= upper)))
            hits.append(covers)
            supported = np.all(lower > 0.) and np.all(upper < 1.)
            fitted = (panel + .5) / (resets + 1.)
            calibrated, nominal = [], []
            for goal, population in zip(GAIN_TARGETS, exact, strict=True):
                bound = bound_from_information(bank, evidence, goal, common_support=supported)
                point = charge_lower(bank, fitted, price, goal)
                if covers and population is not None and (bound is None or bound > population + 1.e-3):
                    raise ValueError('an interval covering each law must give an optimistic charge bound')
                calibrated.append(CHARGE_LIMIT + 1 if bound is None else bound)
                nominal.append(CHARGE_LIMIT + 1 if point is None else point)
            interval_bounds.append(calibrated)
            nominal_bounds.append(nominal)
        for goal, population, bound, point in zip(GAIN_TARGETS, exact, np.asarray(interval_bounds).T,
                                                  np.asarray(nominal_bounds).T, strict=True):
            deadline = 64 if population is None else ceil(population) - 1
            yield dict(fixture=name, target=goal, resets_per_law_query=resets, panels=PANELS,
                       joint_coverage=float(np.mean(hits)), supplied_lower=population, deadline=deadline,
                       calibrated_median=float(np.median(bound)), fitted_median=float(np.median(point)),
                       median_fraction=float(np.median(bound) / population) if population else None,
                       calibrated_rules_out=float(np.mean(bound > deadline)), fitted_rules_out=float(np.mean(point > deadline)),
                       fitted_exceeds_supplied=float(np.mean(point > population + 1.e-3)) if population else None)


def run(workers):
    cases = [case for case in examples() if case[0] != 'shared_adequate_policy']
    cases.extend((f'branching_{horizon}_decisions', bank, retention, np.ones(len(retention[0])))
                 for horizon, bank, retention in branching_cases())
    with ProcessPoolExecutor(max_workers=workers) as pool:
        groups = pool.map(records, [(number, *case) for number, case in enumerate(cases)])
        return [row for results in groups for row in results]


def records(item):
    return list(comparison(item))


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output', type=Path, required=True)
    parser.add_argument('--workers', type=int, default=3)
    args = parser.parse_args()
    write_csv(args.output, run(args.workers))
