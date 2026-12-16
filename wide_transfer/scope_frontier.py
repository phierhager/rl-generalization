"""Compute the best attainable guard on a finite law of deviation paths."""

from dataclasses import dataclass
from itertools import pairwise, takewhile
from math import fsum, isclose

import numpy as np
from scipy.optimize import Bounds, LinearConstraint, milp


@dataclass(frozen=True)
class Path:
    keys: tuple
    mass: float
    payouts: tuple[float, ...]
    harms: tuple[float, ...]


@dataclass(frozen=True)
class Scope:
    keys: frozenset
    gain: float
    changes: float
    exposure: float
    harm: float
    conditional_harm: float | None


def frontier(paths, gain_target, risk=.05, *, objective='changes'):
    """Choose which keys to admit before withdrawing on the first refused key.

    Each path supplies its probability and mean payout and raw harm for each
    possible retained prefix, including the unchanged reference. Payout and
    harm can instead be simultaneous lower and upper values, respectively,
    given the trusted reference mean. This optimization uses the supplied
    path law. A scope chosen from estimated outcomes needs a separate audit.
    """
    paths = tuple(paths)
    if (not paths or not 0. < gain_target <= 1. or not 0. <= risk <= 1. or objective not in ('changes', 'gain')
            or not isclose(fsum(path.mass for path in paths), 1., rel_tol=0., abs_tol=1e-12)
            or any(not 0. <= path.mass <= 1. or len(path.payouts) != len(path.keys) + 1
                   or len(path.harms) != len(path.payouts)
                   or any(not 0. <= value <= 1. for value in (*path.payouts, *path.harms)) for path in paths)):
        raise ValueError('provide a bounded law over observable deviation paths and retained-prefix outcomes')

    keys = tuple(dict.fromkeys(key for path in paths for key in path.keys))
    if not keys:
        return None
    prefix_columns = {frozenset((key,)): index for index, key in enumerate(keys)}
    path_prefixes = []
    for path in paths:
        prefixes, required = [], frozenset()
        for key in path.keys:
            required |= {key}
            prefixes.append(prefix_columns.setdefault(required, len(prefix_columns)))
        path_prefixes.append(prefixes)

    width = len(prefix_columns)
    changes, gain, harm, conditional = (np.zeros(width) for _ in range(4))
    shared_harm = fsum(path.mass * path.harms[0] for path in paths)
    for path, prefixes in zip(paths, path_prefixes, strict=True):
        for index, (column, (before, after), (old_risk, new_risk)) in enumerate(
                zip(prefixes, pairwise(path.payouts), pairwise(path.harms), strict=True)):
            changes[column] += path.mass
            gain[column] += path.mass * (after - before)
            harm[column] += path.mass * (new_risk - old_risk)
            conditional[column] += path.mass * ((new_risk - risk) if index == 0 else (new_risk - old_risk))

    constraints = [-gain, harm, conditional]
    upper = [-gain_target, risk - shared_harm, 0.]
    single = {key: index for index, key in enumerate(keys)}
    for required, index in prefix_columns.items():
        if len(required) == 1:
            continue
        relation = np.zeros(width)
        for key in required:
            original = single[key]
            bound = np.zeros(width)
            bound[index], bound[original] = 1., -1.
            constraints.append(bound)
            upper.append(0.)
            relation[original] = 1.
        relation[index] = -1.
        constraints.append(relation)
        upper.append(len(required) - 1.)
    priority = changes if objective == 'changes' else gain
    result = milp(-priority, integrality=np.ones(width), bounds=Bounds(0., 1.),
                  constraints=LinearConstraint(constraints, -np.inf, upper), options={'mip_rel_gap': 0.})
    if result.status == 2:
        return None
    if not result.success:
        raise ValueError(f'could not solve the scope frontier: {result.message}')

    accepted = frozenset(key for key, take in zip(keys, result.x[:len(keys)], strict=True) if take >= .5)
    realized = [(path, sum(1 for _ in takewhile(accepted.__contains__, path.keys))) for path in paths]
    earned = fsum(path.mass * (path.payouts[length] - path.payouts[0]) for path, length in realized)
    loss = fsum(path.mass * path.harms[length] for path, length in realized)
    exposed = fsum(path.mass for path, length in realized if length)
    changed_loss = fsum(path.mass * path.harms[length] for path, length in realized if length)
    if earned < gain_target - 1e-10 or max(loss - risk, changed_loss - risk * exposed) > 1e-10:
        raise ValueError('the proposed scope violated its direct gain or harm computation')
    return Scope(accepted, earned, fsum(path.mass * length for path, length in realized), exposed, loss,
                 changed_loss / exposed if exposed else None)
