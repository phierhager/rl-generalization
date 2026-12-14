"""Compare adaptive decision and identification objectives in two finite certificates."""

import argparse
from collections import defaultdict
from functools import lru_cache
from itertools import product
from math import log
from pathlib import Path

from confirmatory.study import write_csv


class QueryTree:
    def __init__(self, states, measurements, returns, objective, *, unqueried_only=False):
        self.states = tuple(states)
        self.measurements = tuple(tuple(sensor(state) for state in self.states) for sensor in measurements)
        self.payoffs = tuple(tuple(benefit(state) for benefit in returns) for state in self.states)
        self.objective = objective
        self.unqueried_only = unqueried_only

    @lru_cache(maxsize=None)
    def decision(self, compatible, options):
        if not compatible:
            return 0, 0.
        action, score = 0, 0.
        candidates = (tuple(index + 1 for index in options) if self.unqueried_only
                      else range(1, len(self.payoffs[0])))
        for candidate in candidates:
            values = tuple(self.payoffs[state][candidate] for state in compatible)
            if min(values) > 0. and sum(values) > score:
                action, score = candidate, sum(values)
        return action, score

    def partition(self, compatible, measurement):
        cells = defaultdict(list)
        for state in compatible:
            cells[self.measurements[measurement][state]].append(state)
        return {answer: tuple(members) for answer, members in cells.items()}

    @lru_cache(maxsize=None)
    def fit(self, compatible, options, remaining):
        if self.objective == 'gain':
            score = self.decision(compatible, options)[1]
        else:
            score = -len(compatible) * log(len(compatible))
        selected = None
        if not remaining:
            return selected, score
        for measurement in options:
            branches = self.partition(compatible, measurement)
            if len(branches) < 2:
                continue
            rest = tuple(index for index in options if index != measurement)
            total = sum(self.fit(part, rest, remaining - 1)[1] for part in branches.values())
            if total > score + 1e-9:
                selected, score = measurement, total
        return selected, score

    def apply(self, initial, options, remaining, read):
        used = []
        matched = initial
        while remaining and matched:
            measurement, _ = self.fit(matched, options, remaining)
            if measurement is None:
                break
            matched = self.partition(matched, measurement).get(read(measurement), ())
            options = tuple(index for index in options if index != measurement)
            used.append(measurement)
            remaining -= 1
        return self.decision(matched, options)[0], used, bool(matched)


def motion(law, expanded):
    def value(state, time):
        position, speed, acceleration, jerk, _ = state
        return (position + time * speed + time * (time + 1) // 2 * acceleration
                + time * (time + 1) * (time + 2) // 6 * jerk)

    levels = range(-2, 3)
    model = tuple(product(levels, levels, (-1, 0, 1), (-1, 0, 1) if expanded else (0,), range(5)))
    population = tuple(product(levels, levels, (-1, 0, 1), (-1, 1) if law == 'jerk' else (0,), range(5)))

    def camera(time):
        return lambda state: value(state, time) // 3

    measurements = (camera(0), camera(-1), camera(-2), camera(-3), lambda state: state[-1])
    returns = (lambda _: 0., lambda state: value(state, 12) - 1., lambda state: -value(state, 12) - 1.)
    return model, population, measurements, returns, (0,)


def gaps(law, expanded):
    size, width = 15, 4

    def intervals(length):
        return tuple((start, start + length) for start in range(1, size - length))

    support = (None, *intervals(width))
    model = (*support, *intervals(1)) if expanded else support
    population = (None, *intervals(1)) if law == 'thin' else support

    def gate(action):
        return lambda hazard: int(hazard is None or not hazard[0] <= action < hazard[1])

    def benefit(action):
        safe = gate(action)
        gain = 1. - abs(action - size // 2) / (1. + size // 2)
        return lambda hazard: gain if safe(hazard) else -1.

    measurements = tuple(map(gate, range(1, size - 1)))
    returns = (lambda _: 0., *map(benefit, range(1, size - 1)))
    return model, population, measurements, returns, ()


def assess(family, law, expanded, objective, budget):
    hypotheses, population, sensors, returns, observed = family(law, expanded)
    tree = QueryTree(hypotheses, sensors, returns, objective, unqueried_only=family is gaps)
    options = tuple(index for index in range(len(sensors)) if index not in observed)
    gain = optimal = approved = harms = queries = unsupported = 0
    for state in population:
        read = lambda index: sensors[index](state)
        baseline = tuple(i for i in range(len(hypotheses)) if all(tree.measurements[k][i] == read(k) for k in observed))
        decision, used, supported = tree.apply(baseline, options, budget, read)
        outcome = returns[decision](state)
        gain += outcome
        optimal += max(benefit(state) for benefit in returns)
        approved += bool(decision)
        harms += outcome < 0.
        queries += len(used)
        unsupported += not supported
    tree.fit.cache_clear()
    tree.decision.cache_clear()
    return dict(family=family.__name__, law=law, expanded=expanded, objective=objective, budget=budget,
                cases=len(population), gain_fraction=gain/optimal, approved=approved, harms=harms,
                conditional_harm=harms/approved if approved else None, mean_queries=queries/len(population),
                unsupported=unsupported)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output', type=Path, required=True)
    args = parser.parse_args()
    cases = ((family, law, expanded, objective, budget)
             for family, alternative in ((motion, 'jerk'), (gaps, 'thin'))
             for law, expanded, objective, budget in product(('ordinary', alternative), (False, True),
                                                              ('gain', 'identification'), range(4)))
    write_csv(args.output, [assess(*case) for case in cases])
