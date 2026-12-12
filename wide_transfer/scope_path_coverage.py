"""Exact coverage of repeated scope checks along ordered policy deviations."""

from collections import Counter
from dataclasses import dataclass
from functools import cache
from math import fsum, isclose


@dataclass(frozen=True)
class ScopePaths:
    exposure: float
    completion: float
    withdrawals: float
    changes: float
    harm_lower: float
    harm_upper: float
    exposed_harm_lower: float | None
    exposed_harm_upper: float | None


def retention(fitting, paths, episodes, repeats, groups=None):
    """Yield probabilities for each possible retained prefix on each path."""
    fitting = tuple(fitting)
    if (type(episodes) is not int or episodes < 1 or type(repeats) is not int or repeats < 1
            or not isclose(fsum(mass for _, _, mass in fitting), 1., rel_tol=0., abs_tol=1e-12)
            or any(not 0. <= mass <= 1. or type(loss) is not bool for _, loss, mass in fitting)):
        raise ValueError('use a bounded probability distribution over fitting paths')
    groups = {} if groups is None else groups
    encoded = tuple((frozenset(groups.get(key, key) for key in path), loss, mass) for path, loss, mass in fitting)

    @cache
    def checked(required):
        if not required:
            return 1.
        benign = Counter()
        targets = tuple(required)
        for keys, loss, mass in encoded:
            overlap = keys & required
            if not loss or not overlap:
                benign[tuple(key in overlap for key in targets)] += mass
        states = {(0,) * len(targets): 1.}
        for _ in range(episodes):
            updated = Counter()
            for counts, probability in states.items():
                for hits, mass in benign.items():
                    if mass:
                        state = tuple(min(repeats, count + hit) for count, hit in zip(counts, hits, strict=True))
                        updated[state] += probability * mass
            states = updated
        return states.get((repeats,) * len(targets), 0.)

    for path in paths:
        surviving = [1.]
        required = frozenset()
        for key in path:
            required |= {groups.get(key, key)}
            surviving.append(min(surviving[-1], checked(required)))
        yield tuple(left - right for left, right in zip(surviving, (*surviving[1:], 0.), strict=True))


def forecast(fitting, deployment, episodes, repeats, groups=None):
    """Average guarded outcomes over independent fits and deployment draws.

    Fitting rows contain a path of scope keys, a raw loss flag, and probability.
    Deployment rows contain a path, the raw loss flags after each possible
    retained prefix (including length zero), and probability. A None flag
    gives the full range for that prefix. Keys are hashable, and optional
    fixed groups give keys a common count and veto. The guard reverts to the
    reference at the first withheld change and stays there.
    """
    deployment = tuple(deployment)
    if (not isclose(fsum(mass for _, _, mass in deployment), 1., rel_tol=0., abs_tol=1e-12)
            or any(not 0. <= mass <= 1. or len(flags) != len(path) + 1
                   or any(flag is not None and type(flag) is not bool for flag in flags)
                   for path, flags, mass in deployment)):
        raise ValueError('use a bounded probability distribution over deployment paths')
    weights = retention(fitting, (path for path, _, _ in deployment), episodes, repeats, groups)
    exposure = completion = withdrawals = changes = lower = upper = exposed_lower = exposed_upper = 0.
    for (path, flags, mass), probabilities in zip(deployment, weights, strict=True):
        if path:
            exposure += mass * (1. - probabilities[0])
            completion += mass * probabilities[-1]
            withdrawals += mass * (1. - probabilities[-1])
            changes += mass * fsum(length * chance for length, chance in enumerate(probabilities))
        for length, (flag, chance) in enumerate(zip(flags, probabilities, strict=True)):
            weight = mass * chance
            if flag is True:
                lower += weight
                exposed_lower += weight if length else 0.
            if flag is not False:
                upper += weight
                exposed_upper += weight if length else 0.
    return ScopePaths(exposure, completion, withdrawals, changes, lower, upper,
                      exposed_lower / exposure if exposure else None, exposed_upper / exposure if exposure else None)
