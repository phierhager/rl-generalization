"""Bound ordinary service harm after zero losses across protected reset modes."""

from dataclasses import dataclass
from math import ceil, expm1, log, log1p

import numpy as np
from scipy.optimize import linprog

from wide_transfer.stochastic_effects import lower_event
from wide_transfer.study import upper_binomial


@dataclass(frozen=True)
class ChallengeDesign:
    probabilities: tuple[float, ...]
    worst_case_test_risk: float
    required_trials: int | None


def _strata(ordinary, modes, stratum_upper):
    ordinary, modes = (np.asarray(values, dtype=float) for values in (ordinary, modes))
    if (ordinary.ndim != 1 or not ordinary.size or modes.ndim != 2 or not len(modes) or modes.shape[1] != ordinary.size
            or np.any((ordinary < 0) | (ordinary > 1)) or np.any((modes < 0) | (modes > 1))
            or not np.isclose(ordinary.sum(), 1., rtol=0., atol=1e-12)
            or not np.allclose(modes.sum(axis=1), 1., rtol=0., atol=1e-12)):
        raise ValueError("provide consistent ordinary and protected reset probabilities over shared strata")
    return ordinary, modes, _limits(ordinary, stratum_upper)


def _limits(ordinary, stratum_upper):
    upper = np.ones_like(ordinary) if stratum_upper is None else np.asarray(stratum_upper, dtype=float)
    if upper.shape != ordinary.shape or not np.all((upper >= 0) & (upper <= 1)):
        raise ValueError("each independently supported stratum limit must be a probability")
    return upper


def _zero_loss(ordinary, modes, counts, tail, upper):
    counts = np.asarray(counts)
    if (counts.shape != (len(modes),) or counts.dtype.kind not in "iu" or np.any(counts < 0)
            or counts.sum() <= 0 or not 0 < tail < 1):
        raise ValueError("provide fixed nonnegative sample counts and a valid error allowance")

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


def episode_upper(ordinary, modes, counts, *, tail, stratum_upper=None):
    """Use the registered reset mixture weights and a zero-loss protected audit.

    Every row of modes gives stratum probabilities for one reset mode.
    Counts are fixed before outcomes. All modes share the same conditional
    policy harm law within each stratum. Stratum-specific upper bounds, if
    supplied, need independent evidence. The result is an upper bound on
    ordinary episode harm after zero losses across all assigned tests.
    """
    ordinary, modes, upper = _strata(ordinary, modes, stratum_upper)
    return _zero_loss(ordinary, modes, counts, tail, upper)


def calibrated_episode_upper(ordinary_counts, mode_counts, test_counts, *, mixture_tail, test_tail, stratum_upper=None):
    """Bound reset frequencies from an independent sample of observable strata.

    Use an upper bound for each ordinary frequency and a lower bound for each
    protected frequency. The policy tests are a disjoint zero-loss audit.
    The combined error allowance includes both supplied tails and any error
    allowance for the optional stratum risk limits.
    """
    ordinary, modes = (np.asarray(value) for value in (ordinary_counts, mode_counts))
    if (ordinary.ndim != 1 or not ordinary.size or ordinary.dtype.kind not in "iu" or np.any(ordinary < 0)
            or ordinary.sum() <= 0 or modes.ndim != 2 or not len(modes) or modes.shape[1] != ordinary.size
            or modes.dtype.kind not in "iu" or np.any(modes < 0) or np.any(modes.sum(axis=1) <= 0)
            or not 0 < test_tail < 1 or not 0 < mixture_tail < 1 - test_tail):
        raise ValueError("provide independent observable stratum counts and valid joint error allowances")
    error = mixture_tail / (ordinary.size * (len(modes) + 1))
    ordinary_upper = np.array([upper_binomial(int(n), int(ordinary.sum()), error) for n in ordinary])
    modes_lower = np.array([[lower_event(int(n), int(row.sum()), error) for n in row] for row in modes])
    return _zero_loss(ordinary_upper, modes_lower, test_counts, test_tail, _limits(ordinary_upper, stratum_upper))


def design(ordinary, modes, risk_limit, *, tail, stratum_upper=None):
    """Choose iid protected reset weights to expose any unsafe ordinary risk law.

    The inner adversary selects stratum risks within the independently known
    limits and with ordinary harm at least risk_limit. The returned mixture
    maximizes the minimum protected loss probability over these alternatives.
    Required trials controls the chance of zero failures under every such law.
    """
    ordinary, modes, upper = _strata(ordinary, modes, stratum_upper)
    if not 0 < risk_limit < 1 or not 0 < tail < 1:
        raise ValueError("provide interior ordinary risk and error allowances")
    if ordinary @ upper <= risk_limit:
        return ChallengeDesign((1., *(0. for _ in modes[1:])), 0., 0)

    # Dual of minimizing test harm at fixed minimum ordinary harm.
    mode_count, count = modes.shape
    constraints = np.column_stack((-modes.T, ordinary, -np.eye(count)))
    objective = np.r_[np.zeros(mode_count), -risk_limit, upper]
    total = np.r_[np.ones(mode_count), np.zeros(count + 1)]
    answer = linprog(objective, A_ub=constraints, b_ub=np.zeros(count), A_eq=[total], b_eq=[1.],
                     bounds=(0., None), method="highs")
    if not answer.success:
        raise ValueError(f"the protected reset design could not be solved: {answer.message}")
    probabilities = np.maximum(answer.x[:mode_count], 0.)
    probabilities /= probabilities.sum()
    exposure = probabilities @ modes

    # Recompute the adversary under the achieved weights for the sample count.
    priority = np.divide(exposure, ordinary, out=np.full_like(exposure, np.inf), where=ordinary > 0.)
    remaining, minimum = risk_limit, 0.
    for index in np.argsort(priority):
        if not remaining:
            break
        if ordinary[index] > 0.:
            mass = min(ordinary[index] * upper[index], remaining)
            minimum += priority[index] * mass
            remaining = max(0., remaining - mass)
    minimum = min(1., minimum)
    if minimum == 0.:
        required = None
    elif minimum == 1.:
        required = 1
    else:
        required = ceil(log(tail) / log1p(-minimum))
    return ChallengeDesign(tuple(probabilities.tolist()), float(minimum), required)


def lease_upper(episode_risk, episodes, assignment=1.):
    """Integrate an independent role coin on the first raw-loss stop."""
    if not 0 <= episode_risk <= 1 or type(episodes) is not int or episodes < 1 or not 0 <= assignment <= 1:
        raise ValueError("provide valid independent service episodes and a role probability")
    if episode_risk == 1.:
        return assignment
    return -assignment * expm1(episodes * log1p(-episode_risk))
