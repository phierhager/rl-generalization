"""Allocate a protected logging mixture using public command signatures."""

from collections import defaultdict

import numpy as np
from scipy.optimize import linprog


INCUMBENT_MASS = .20
UNIFORM_RESERVE = .25


def command_signature(policy, path, horizon):
    context = policy.representation.start(path[0])
    commands = []
    for age, observation in enumerate(path[1:], 1):
        command = policy.action(context, horizon - age + 1)
        commands.append(command)
        context = policy.representation.advance(context, command, observation)
    commands.append(policy.action(context, horizon - len(path) + 1))
    return tuple(commands)


def compatible_groups(policies, paths, horizon):
    """Replay the same discovery observations under each candidate for design only."""
    groups = set()
    for path in paths:
        if not path:
            continue
        equivalents = defaultdict(list)
        for index, policy in enumerate(policies):
            signature = command_signature(policy, path, horizon)
            equivalents[signature].append(index)
        groups.update(tuple(group) for group in equivalents.values())
    return tuple(sorted(groups))


def default_weights(count):
    if count == 1:
        return (1.,)
    share = (1. - INCUMBENT_MASS) / (count - 1)
    return (INCUMBENT_MASS,) + (share,) * (count - 1)


def balanced_cover(policies, paths, horizon):
    """Maximize the least probability of a discovered command sequence."""
    count = len(policies)
    nominal = default_weights(count)
    groups = compatible_groups(policies, paths, horizon)
    if count == 1 or not groups:
        return nominal, groups
    objective = np.zeros(count + 1)
    objective[-1] = -1.
    constraints = np.zeros((len(groups), count + 1))
    for row, indices in enumerate(groups):
        constraints[row, list(indices)] = -1.
    constraints[:, -1] = 1.
    total = np.ones((1, count + 1))
    total[:, -1] = 0.
    bounds = [(mass * UNIFORM_RESERVE, 1.) for mass in nominal]
    bounds[0] = INCUMBENT_MASS, 1.
    result = linprog(objective, A_ub=constraints, b_ub=np.zeros(len(groups)), A_eq=total, b_eq=[1.],
                     bounds=[*bounds, (0., 1.)], method='highs')
    if not result.success:
        raise ValueError(f'the known-support allocation failed with a feasible nominal mixture: {result.message}')
    allocation = tuple(float(weight) for weight in result.x[:-1])
    return allocation, groups
