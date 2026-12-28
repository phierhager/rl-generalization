"""Calculate local action ambiguity under the registered censored buffer law."""

import argparse
from collections import defaultdict
from itertools import product
from math import exp
from pathlib import Path

import numpy as np
from scipy.optimize import linprog

from confirmatory.study import write_json
from wide_transfer.live_action_history_scope_transfer_external_tasks import COMMANDS, CensoredBuffers
from wide_transfer.scope_monitor_tasks import KEEP


LAW = 'observation'
INPUTS = tuple(product(range(3), range(2)))
TOLERANCE = 1.e-12


def credit(loads, arrival, target):
    costs = CensoredBuffers.costs(loads, arrival, target, LAW)
    best = min(costs)
    return tuple(exp(-.53 * (cost - best)) for cost in costs)


def pure_guarantee(credits):
    return float(credits.min(axis=0).max())


def randomized_guarantee(credits):
    actions = len(COMMANDS)
    answer = linprog(np.r_[np.zeros(actions), -1.], A_ub=np.c_[-credits, np.ones(len(credits))],
                     b_ub=np.zeros(len(credits)), A_eq=[np.r_[np.ones(actions), 0.]], b_eq=[1.],
                     bounds=(0., 1.), method='highs')
    if not answer.success or not pure_guarantee(credits) - TOLERANCE <= answer.x[-1] <= 1. + TOLERANCE:
        raise ValueError('the local mixture must be feasible and include every pure command')
    return float(answer.x[-1])


def probe(hidden, arrival, command):
    successors = defaultdict(set)
    for loads in hidden:
        next_loads = CensoredBuffers.transition(loads, arrival, command, LAW)
        successors[sum(next_loads)].add(next_loads)
    worst = min(pure_guarantee(np.array([credit(loads, *values) for loads in group]))
                for group, values in product(successors.values(), INPUTS))
    return dict(command=command, largest_next_state_set=max(map(len, successors.values())), next_credit=worst)


def evaluate():
    by_total = defaultdict(list)
    for loads in product(range(CensoredBuffers.bins), repeat=2):
        by_total[sum(loads)].append(loads)
    cells = []
    for total, hidden in sorted(by_total.items()):
        if len(hidden) < 2:
            continue
        for arrival, target in INPUTS:
            grades = np.array([credit(loads, arrival, target) for loads in hidden])
            immediate = (*map(float, grades.min(axis=0)), 0.)
            tests = [dict(probe(hidden, arrival, command), current_credit=lower)
                     for command, lower in zip((*COMMANDS, KEEP), immediate, strict=True)]
            cells.append(dict(total=total, arrival=arrival, target=target, hidden_states=len(hidden),
                              pure_credit=pure_guarantee(grades), mixed_credit=randomized_guarantee(grades), probes=tests))
    return cells


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output', required=True, type=Path)
    args = parser.parse_args()
    write_json(args.output, evaluate())
