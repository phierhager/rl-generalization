"""Bound the deadline frontier of safe release and compare protected allocations."""

import argparse
from itertools import product
from pathlib import Path

import numpy as np
from scipy.optimize import linprog
from scipy.special import rel_entr

from confirmatory.study import write_csv


DELTA = .05
COST = np.array([12, 20, 36, 8])
CAPS = 512, 2048, 8192
FIXTURES = {
    'shared_query': ((.18, .48, .5, .5), (.24, .46, .49, .5), (.16, .47, .48, .5)),
    'complementary_queries': ((.17, .46, .5, .5), (.49, .16, .46, .5), (.5, .48, .13, .49)),
    'weak_alternative': ((.17, .46, .5, .5), (.49, .16, .46, .5), (.49, .48, .42, .495)),
    'exact_alias': ((.17, .46, .5, .5), (.49, .16, .46, .5), (.5, .5, .5, .5)),
}
UNIFORM, STATIC, ADAPTIVE = ARMS = 'uniform_queries', 'fixed_information_rate', 'remaining_world_information_rate'


def binary_kl(p, q):
    return rel_entr(p, q) + rel_entr(1. - p, 1. - q)


def rate(information):
    width = len(COST)
    if np.any(np.all(information == 0., axis=1)):
        return 0., np.full(width, 1. / width)
    inequality = np.vstack((np.column_stack((-information, np.ones(len(information)))),
                            np.append(COST, 0.)))
    program = linprog(np.append(np.zeros(width), -1.), A_ub=inequality,
                      b_ub=np.append(np.zeros(len(information)), 1.), bounds=(0., None), method='highs')
    if not program.success:
        raise ValueError('the information-rate program could not be solved')
    assignments = program.x[:-1]
    dual = np.maximum(0., -program.ineqlin.marginals[:-1])
    dual /= dual.sum()
    upper = float(np.max(dual @ information / COST))
    return upper, assignments / assignments.sum()


def release_upper(info_rate, time):
    left = np.full_like(time, DELTA, dtype=float)
    right = np.ones_like(left)
    for _ in range(45):
        middle = (left + right) / 2.
        allowed = binary_kl(middle, DELTA) <= info_rate * time
        left = np.where(allowed, middle, left)
        right = np.where(allowed, right, middle)
    return right


def weights(information):
    count = len(information)
    distribution = np.zeros((2 ** count, len(COST)))
    rates = np.zeros(len(distribution))
    for mask in range(1, len(distribution)):
        rows = [index for index in range(count) if mask & (1 << index)]
        rates[mask], distribution[mask] = rate(information[rows])
    return rates, np.cumsum(distribution, axis=1)


def simulate(alternatives, allocation, law, samples, seed):
    generator = np.random.default_rng(seed)
    probabilities = np.full(len(COST), .5) if law == 0 else alternatives[law - 1]
    information = binary_kl(.5, alternatives)
    rates, cumulative = weights(information)
    arms = np.arange(1, len(COST) + 1) / len(COST)
    world_bits = 1 << np.arange(len(alternatives))
    all_worlds = len(cumulative) - 1
    horizon = CAPS[-1]
    released = np.full(samples, horizon + 1)
    if rates[-1] == 0. and allocation != UNIFORM:
        return released

    accrued = np.zeros((samples, len(alternatives)))
    spent = np.zeros(samples, dtype=int)
    unresolved = np.ones_like(accrued, dtype=bool)
    ids = np.arange(samples)
    while ids.size:
        if allocation == ADAPTIVE:
            choices = cumulative[unresolved[ids] @ world_bits]
        elif allocation == STATIC:
            choices = cumulative[all_worlds]
        else:
            choices = arms
        query = np.minimum((generator.random((len(ids), 1)) > choices).sum(axis=1), len(COST) - 1)
        after = spent[ids] + COST[query]
        possible = after <= horizon
        ids, query, after = ids[possible], query[possible], after[possible]
        positive = generator.random(len(ids)) < probabilities[query]
        p_bad = alternatives[:, query].T
        accrued[ids] += np.where(positive[:, None], np.log(.5 / p_bad), np.log(.5 / (1. - p_bad)))
        spent[ids] = after
        unresolved[ids] &= accrued[ids] < -np.log(DELTA)
        finished = ~unresolved[ids].any(axis=1)
        released[ids[finished]] = after[finished]
        ids = ids[~finished]
    return released


def evaluate(samples):
    for number, (name, probabilities) in enumerate(FIXTURES.items()):
        alternatives = np.asarray(probabilities)
        peak_rate, _ = rate(binary_kl(.5, alternatives))
        bounds = release_upper(peak_rate, np.arange(CAPS[-1] + 1))
        for arm, law in product(ARMS, range(len(alternatives) + 1)):
            released = simulate(alternatives, arm, law, samples, 402717 + 19 * number + law)
            for cost in CAPS:
                released_rate = float(np.mean(released <= cost))
                gain = float(np.maximum(0., cost-released).mean() / cost) if law == 0 else None
                yield dict(fixture=name, arm=arm, law=law, samples=samples, deadline=cost,
                           information_rate=peak_rate, release=released_rate, oracle_gain=gain,
                           favorable_release_upper=float(bounds[cost]),
                           favorable_gain_upper=float(bounds[:cost].mean()))


if __name__ == '__main__':
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument('--samples', type=int, default=8192)
    cli.add_argument('--output', type=Path, required=True)
    args = cli.parse_args()
    if args.samples < 1:
        cli.error('use a positive number of replications')
    write_csv(args.output, list(evaluate(args.samples)))
