"""Evaluate the full retained-cue policy class for stationary nested quotas."""

from fractions import Fraction
from itertools import combinations, product
from functools import cache

import numpy as np

from wide_transfer import public_cue_memory as cue
from wide_transfer import public_cue_transfer_external_tasks as tasks
from wide_transfer.lease_retention_tasks import DRIVE
from wide_transfer.scope_monitor_tasks import FAST, KEEP


TASK = tasks.NestedQuotas
LABELS = (0, 1, 2, 3, 5, 6)
COMMANDS = (FAST, *DRIVE)


@cache
def public_groups():
    schedules = list(combinations(range(2, TASK.period - 2), 4))
    rows, required = [], []
    for quota, schedule, first_material in product(range(3), schedules, combinations(range(4), 2)):
        words = [0] * TASK.period
        words[0] = quota + 1
        for index, time in enumerate(schedule):
            words[time] = 5 if index in first_material else 6
        rows.append(words)
        required.append(quota)
    return np.asarray(rows, dtype=np.int8).T, np.asarray(required, dtype=np.int8)


def counts(spec):
    labels, commands, remembers, gap = spec
    if not remembers:
        raise ValueError('the frozen retained policy always remembers')
    states = [(KEEP, 0), *((command, parity) for command in commands for parity in (0, 1))]
    words, quota = public_groups()
    shape = (len(states), len(quota))
    held = np.broadcast_to(np.asarray([command for command, _ in states])[:, None], shape)
    odd = np.broadcast_to(np.asarray([parity for _, parity in states])[:, None], shape)
    population = [
        (cap, np.zeros(shape, dtype=np.int8), np.zeros(shape, dtype=np.int8), np.zeros(shape, dtype=np.int8))
        for cap in (4, 2)
    ]
    for reading in words:
        first, second = (reading == label for label in labels)
        cue_present = first | second
        held = np.where(first, commands[0], np.where(second, commands[1], held))
        odd = np.where(cue_present, 0, 1 - odd)
        action = np.where((held != KEEP) & (odd == 1), gap, held) if gap is not None else held
        for cap, used, left, right in population:
            available = (reading >= 5) & (used < cap)
            take_first, take_second = (available & (action == command) for command in DRIVE)
            used += take_first | take_second
            left += take_first * np.where(reading == 5, 1, 3)
            right += take_second * np.where(reading == 6, 1, 3)

    outgoing = [(held == command) & ((odd == parity) | (held == KEEP)) for command, parity in states]
    kernels = []
    for _, _, left, right in population:
        complete = (left == quota) & (right == 2 - quota)
        kernels.append([[int(value) for value in np.count_nonzero(complete & finish, axis=1)] for finish in outgoing])
    return kernels


def probability(spec):
    kernels = counts(spec)
    vector = [1, 0, 0, 0, 0]
    for group in range(TASK.groups):
        vector = [sum(weight * entries for weight, entries in zip(vector, row, strict=True))
                  for row in kernels[group % 2]]
    return Fraction(sum(vector), len(public_groups()[1]) ** TASK.groups)


if __name__ == '__main__':
    ranking = [(probability(spec), spec) for spec in cue.proposals(combinations(LABELS, 2), COMMANDS, True)]
    print('Policies', len(ranking))
    print('Feasible', sum(probability > 0 for probability, _ in ranking))
    best = max(probability for probability, _ in ranking)
    print('Best exact probability', str(best), float(best))
    print('Best', [spec for probability, spec in ranking if probability == best][:10])
