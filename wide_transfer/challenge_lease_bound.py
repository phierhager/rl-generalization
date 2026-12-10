"""Bound ordinary service harm after zero losses across protected reset modes."""

from math import expm1, log, log1p

import numpy as np


def episode_upper(ordinary, modes, counts, *, tail, stratum_upper=None):
    """Use the registered reset mixture weights and a zero-loss protected audit.

    Every row of modes gives stratum probabilities for one reset mode.
    Counts are fixed before outcomes. All modes share the same conditional
    policy harm law within each stratum. Stratum-specific upper bounds, if
    supplied, need independent evidence. The result is an upper bound on
    ordinary episode harm after zero losses across all assigned tests.
    """
    ordinary, modes = (np.asarray(values, dtype=float) for values in (ordinary, modes))
    counts = np.asarray(counts)
    if (ordinary.ndim != 1 or not ordinary.size or modes.ndim != 2 or modes.shape[1] != ordinary.size
            or counts.shape != (len(modes),) or counts.dtype.kind not in "iu" or np.any(counts < 0)
            or counts.sum() <= 0 or not 0 < tail < 1
            or np.any((ordinary < 0) | (ordinary > 1)) or np.any((modes < 0) | (modes > 1))
            or not np.isclose(ordinary.sum(), 1., rtol=0., atol=1e-12)
            or not np.allclose(modes.sum(axis=1), 1., rtol=0., atol=1e-12)):
        raise ValueError("provide fixed sample counts and consistent probabilities over shared strata")
    upper = np.ones_like(ordinary) if stratum_upper is None else np.asarray(stratum_upper, dtype=float)
    if upper.shape != ordinary.shape or not np.all((upper >= 0) & (upper <= 1)):
        raise ValueError("each independently supported stratum limit must be a probability")

    coverage = counts @ modes
    total = int(counts.sum())
    remaining = -total * expm1(log(tail) / total)
    priority = np.divide(ordinary, coverage, out=np.full_like(ordinary, np.inf), where=coverage > 0.)
    risk = 0.
    for index in np.argsort(-priority):
        possible = upper[index]
        if coverage[index] > 0.:
            possible = min(possible, remaining / coverage[index])
            remaining = max(0., remaining - possible * coverage[index])
        risk += ordinary[index] * possible
    return min(1., float(risk))


def lease_upper(episode_risk, episodes, assignment=1.):
    """Integrate an independent role coin on the first raw-loss stop."""
    if not 0 <= episode_risk <= 1 or type(episodes) is not int or episodes < 1 or not 0 <= assignment <= 1:
        raise ValueError("provide valid independent service episodes and a role probability")
    if episode_risk == 1.:
        return assignment
    return -assignment * expm1(episodes * log1p(-episode_risk))
