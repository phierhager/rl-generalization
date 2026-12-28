"""Propagate exact censored state sets under a fixed, randomized command stream."""

from collections import defaultdict
from functools import cache
from itertools import product
from pathlib import Path
from statistics import mean
import argparse

import numpy as np

from confirmatory.study import write_json
from wide_transfer import buffer_censored_decision_diagnostic as probe


BINS = probe.CensoredBuffers.bins
STATES = tuple(product(range(BINS), repeat=2))
ACTIONS = (*probe.COMMANDS, probe.KEEP)
EVENTS = tuple(product(range(3), ACTIONS))
DEPTHS = (0, 1, 2, 4, 8, 16)
REVEAL = .23
TRANSITIONS = {(state, arrival, action): probe.CensoredBuffers.transition(state, arrival, action, probe.LAW)
               for state, (arrival, action) in product(STATES, EVENTS)}
TOTALS = {total: tuple(state for state in STATES if sum(state) == total) for total in range(2 * BINS - 1)}


def stationary():
    lookup = {state: index for index, state in enumerate(STATES)}
    transition = np.zeros((len(STATES), len(STATES)))
    for state, (arrival, action) in product(STATES, EVENTS):
        transition[lookup[state], lookup[TRANSITIONS[state, arrival, action]]] += 1. / len(EVENTS)
    equations = transition.T - np.eye(len(STATES))
    equations[-1] = 1.
    target = np.zeros(len(STATES))
    target[-1] = 1.
    probabilities = np.linalg.solve(equations, target)
    if min(probabilities) <= 0. or not np.allclose(probabilities @ transition, probabilities):
        raise ValueError('require a full-support stationary comparison law')
    return probabilities


@cache
def project(states, arrival, actions, total):
    reachable = {TRANSITIONS[state, arrival, action] for state, action in product(states, actions)}
    return tuple(sorted(state for state in reachable if sum(state) == total))


def advance(distribution, observe_action):
    next_distribution = defaultdict(float)
    for (true_state, compatible, _), mass in distribution.items():
        for arrival, action in EVENTS:
            successor = TRANSITIONS[true_state, arrival, action]
            surviving = project(compatible, arrival, (action,) if observe_action else ACTIONS, sum(successor))
            if successor not in surviving:
                raise ValueError('every matched native path must remain compatible')
            next_distribution[successor, (successor,), False] += mass * REVEAL / len(EVENTS)
            next_distribution[successor, surviving, True] += mass * (1. - REVEAL) / len(EVENTS)
    return next_distribution


@cache
def directions(compatible):
    guarantees = [probe.pure_guarantee(np.array([probe.credit(state, arrival, target) for state in compatible]))
                  for arrival, target in probe.INPUTS]
    return mean(float(value >= 1. - probe.TOLERANCE) for value in guarantees), mean(guarantees)


def summarize(distribution):
    mass = np.zeros(4)
    for (_, compatible, censored), weight in distribution.items():
        if censored:
            decisions, credit = directions(compatible)
            mass += weight * np.array([1., len(compatible) == 1, decisions, credit])
    if not np.isclose(mass[0], 1.-REVEAL) or not np.isclose(sum(distribution.values()), 1.):
        raise ValueError('the propagation must reconcile the censored and total mass')
    names = 'exact_state', 'optimal_decision', 'guaranteed_credit'
    return dict(zip(names, map(float, mass[1:] / mass[0]), strict=True))


def evaluate():
    probability = stationary()
    initial = {(state, compatible, hidden): weight * fraction for state, weight in zip(STATES, probability, strict=True)
               for compatible, hidden, fraction in (((state,), False, REVEAL), (TOTALS[sum(state)], True, 1.-REVEAL))}
    evidence = []
    for observed in (False, True):
        distribution = initial
        for depth in range(DEPTHS[-1] + 1):
            if depth in DEPTHS:
                evidence.append(dict(executed_commands=observed, steps=depth, **summarize(distribution)))
            if depth < DEPTHS[-1]:
                distribution = advance(distribution, observed)
    return evidence


if __name__ == '__main__':
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument('--output', type=Path, required=True)
    write_json(cli.parse_args().output, evaluate())
