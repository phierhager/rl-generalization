"""Compute which policy classes can reach the stack-routing payoff ceiling."""

import argparse
from itertools import combinations, permutations
from pathlib import Path

import numpy as np

from confirmatory.study import write_csv
from wide_transfer import return_map_transfer_external_tasks as task
from wide_transfer.return_occupancy_development import WIDTHS


SCHEDULES = tuple(sorted(set(permutations((0, 0, 1, 1, 2, 2)))))
CYCLIC = tuple(SCHEDULES.index(cycle+cycle) for cycle in permutations(range(3)))
PROFILES, NUISANCE = range(12), range(37)
LAWS = 'stationary', 'dynamics', 'objective', 'observation'


def payoff_table(law):
    altered, alternate = law == 'dynamics', law == 'objective'
    values = []
    for schedule in SCHEDULES:
        scores = []
        for profile in PROFILES:
            taken = totals = task.StackRouting.slots
            lower, upper = task.stack_range(profile, 0, taken, totals, altered, alternate)
            for step, command in enumerate(schedule):
                taken, totals = task.advance(profile, step, taken, totals, command, altered)
            gain = (task.stack_reward(totals, alternate)-lower)/(upper-lower) if upper > lower else 1.
            scores.append(gain)
        values.append(scores)
    return np.asarray(values)


def best_bank(values, size):
    return max(float(values[list(ids)].max(axis=0).mean()) for ids in combinations(range(len(values)), size))


def first_reading(profile, label, law):
    task_class = task.StackRouting
    situation = profile*7*27
    token = 2*4096*situation + task_class.pitch*label
    if law == 'observation':
        return (task_class.scale*token+task_class.offset) % task_class.modulus
    return token


def projected_headroom(values, law, width):
    bins = np.zeros((width, len(values)))
    for profile in PROFILES:
        for tag in NUISANCE:
            context = first_reading(profile, tag, law) % width
            bins[context] += values[:, profile]
    return float(bins.max(axis=1).sum()/(len(PROFILES)*len(NUISANCE)))


def rows():
    for law in LAWS:
        values = payoff_table(law)
        choices = [(projected_headroom(values, law, width), width) for width in WIDTHS]
        marginal, width = max(choices)
        policy_classes = dict(best_cycle=float(values[list(CYCLIC)].mean(axis=1).max()),
                              best_open_loop_fit=best_bank(values, 1), best_two_plan_bank=best_bank(values, 2),
                              best_three_plan_bank=best_bank(values, 3), oracle_projected_selector=marginal,
                              oracle_public_profile_selector=float(values.max(axis=0).mean()))
        yield dict(law=law, schedules=len(values), best_projection=width, **policy_classes)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output', type=Path, required=True)
    args = parser.parse_args()
    write_csv(args.output, list(rows()))
