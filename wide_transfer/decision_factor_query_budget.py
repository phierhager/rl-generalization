"""Price adaptive queries of two independent factors whose parity determines a decision."""

import argparse
from functools import cache
from itertools import product
from math import exp, log
from pathlib import Path

from scipy.stats import binom

from confirmatory.study import write_csv
from wide_transfer.pressure_memory_information_controls import majority


def solver(errors, allowance, *, dependence_robust=False):
    odds = tuple(log((1 - error) / error) for error in errors)

    @cache
    def probabilities(counts):
        return tuple(1 / (1 + exp(-step * evidence)) for step, evidence in zip(odds, counts, strict=True))

    @cache
    def choices(counts):
        state = probabilities(counts)
        branches = []
        for channel, (error, belief) in enumerate(zip(errors, state, strict=True)):
            positive = error + (1 - 2 * error) * belief
            successors = tuple(tuple(value + (offset if index == channel else 0)
                                     for index, value in enumerate(counts)) for offset in (1, -1))
            branches.append(((positive, successors[0]), (1 - positive, successors[1])))
        return branches

    def optimize(price):
        @cache
        def best(counts, remaining):
            left, right = probabilities(counts)
            error_left, error_right = min(left, 1-left), min(right, 1-right)
            if dependence_robust:
                confidence = max(.5, 1 - error_left - error_right)
            else:
                confidence = 1 - error_left - error_right + 2 * error_left * error_right
            options = [(confidence, 0.)]
            if remaining:
                for alternatives in choices(counts):
                    continuations = [(weight, best(state, remaining - 1)) for weight, state in alternatives]
                    options.append((sum(weight * gain for weight, (gain, _) in continuations),
                                    1 + sum(weight * cost for weight, (_, cost) in continuations)))
            return max(options, key=lambda item: (item[0] - price * item[1], -item[1]))

        return best((0, 0), allowance)

    return optimize


def least_expected_queries(optimize, target):
    low, high = 0., 1.
    above, below = optimize(low), optimize(high)
    if target > above[0]:
        raise ValueError('the requested accuracy exceeds the selected query allowance')
    for _ in range(34):
        price = (low + high) / 2
        point = optimize(price)
        if point[0] >= target:
            above, low = point, price
        else:
            below, high = point, price
    weight = (target - below[0]) / (above[0] - below[0])
    cost = weight * above[1] + (1 - weight) * below[1]
    lower = (target - above[0] + low * above[1]) / low
    if abs(cost - lower) > 1e-6:
        raise ValueError('the randomized policy and dual cost bound disagree')
    return cost


def fixed_options(errors, limit):
    options = [(.5, 0, 0, 0)]
    for total in range(2, limit + 1):
        for left in range(1, total):
            right = total - left
            a, b = majority(left, errors[0]), majority(right, errors[1])
            options.append((a * b + (1 - a) * (1 - b), total, left, right))
    return options


def fixed_mixture(options, target):
    def at_target(low, high):
        weight = (target - low[0]) / (high[0] - low[0])
        return (1 - weight) * low[1] + weight * high[1]

    below = [point for point in options if point[0] < target]
    above = [point for point in options if point[0] >= target]
    return min(at_target(low, high) for low, high in product(below, above))


def rows():
    for errors, target in product(((.035, .035), (.035, .12), (.10, .18)), (.80, .90, .95)):
        allowance, rounds = 22, 4
        threshold = target ** (1 / rounds)
        optimize = solver(errors, allowance)
        adaptive = least_expected_queries(optimize, threshold)
        robust = least_expected_queries(solver(errors, allowance, dependence_robust=True), threshold)
        options = fixed_options(errors, allowance)
        _, total, left, right = next(point for point in options if point[0] >= threshold)
        fixed_expected = fixed_mixture(options, threshold)
        if adaptive > fixed_expected + 1e-6:
            raise ValueError('the adaptive optimum must contain all fixed mixtures')
        if robust + 1e-6 < adaptive:
            raise ValueError('the dependence-robust terminal score cannot reduce required evidence')
        yield dict(error_first=errors[0], error_second=errors[1], trajectory_target=target, split_goal=threshold,
                   adaptive_queries=rounds * adaptive, fixed_queries=rounds * total,
                   dependence_robust_queries=rounds * robust,
                   randomized_fixed_queries=rounds * fixed_expected,
                   fixed_first_per_split=left, fixed_second_per_split=right, maximum_per_split=allowance)


def repeat_requirements():
    nominal, false_alarm = .035, .025
    baseline = 2 * nominal * (1 - nominal)
    for changed, power in product((.06, .12, .18), (.80, .95)):
        difference = 2 * changed * (1 - changed)
        for pairs in range(1, 2049):
            threshold = 1 + int(binom.isf(false_alarm, pairs, baseline))
            false_positive = binom.sf(threshold - 1, pairs, baseline)
            detection = binom.sf(threshold - 1, pairs, difference)
            if false_positive <= false_alarm and detection >= power:
                yield dict(nominal_error=nominal, changed_error=changed, expected_power=power,
                           false_alarm_limit=false_alarm, detected=detection, false_alarm=false_positive,
                           replicate_pairs=pairs, threshold=threshold, measurements=2 * pairs)
                break
        else:
            raise ValueError('the desired noise-shift power needs a larger disjoint comparison budget')


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output', type=Path, required=True)
    parser.add_argument('--repeat-audit', type=Path)
    args = parser.parse_args()
    write_csv(args.output, list(rows()))
    if args.repeat_audit:
        write_csv(args.repeat_audit, list(repeat_requirements()))
