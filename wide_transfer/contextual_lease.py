"""Allocate policy deviations across contexts for a fixed service lease."""

from dataclasses import dataclass
from math import expm1, log1p, nextafter

import numpy as np
from scipy.optimize import linprog

from wide_transfer.challenge_lease_bound import lease_upper


@dataclass(frozen=True)
class ContextualLease:
    attempt_probabilities: dict
    gain_lower: float
    displacement_lower: float
    operational_harm_upper: float
    certified: bool


def mean_available(raw_risk, episodes):
    """Average chance the lease survived to the beginning of a request."""
    if not raw_risk:
        return 1.
    return lease_upper(raw_risk, episodes) / (episodes * raw_risk)


def select(bounds, episodes, *, assignment, gain_target, harm_limit):
    """Maximize a lower bound on displacement over a fixed lease.

    Bounds are simultaneous episode-level gain, joint raw harm, and
    disagreement bounds for disjoint contexts at first disagreement. On an
    independent request, attempt the candidate with the selected probability
    in its context. Assign each attempted candidate to service independently
    with probability ``assignment``. The protected reference is safe and
    the lease withdraws on the first attempted raw loss in either role.
    """
    if (not bounds or type(episodes) is not int or episodes < 1 or not 0. < assignment <= 1.
            or not 0. < gain_target <= 1. or not 0. <= harm_limit <= 1.):
        raise ValueError("provide disjoint contextual bounds and a valid fixed lease")
    gain, harm, exposure, exposure_upper = np.asarray([
        (item.gain_lower, item.episode_harm_upper, item.disagreement_lower, item.disagreement_upper)
        for item in bounds.values()
    ]).T
    if (not np.all((-1. <= gain) & (gain <= 1.) & (0. <= harm) & (harm <= 1.)
                   & (0. <= exposure) & (exposure <= exposure_upper) & (exposure_upper <= 1.))
            or exposure.sum() > 1. + 1e-12):
        raise ValueError("the contextual episode bounds are inconsistent")

    eligible = gain > 0.
    cap = 1. if harm_limit >= assignment else nextafter(-expm1(log1p(-harm_limit / assignment) / episodes), 0.)
    raw_cap = min(cap, float(harm[eligible].sum()))
    lower_availability = assignment * mean_available(raw_cap, episodes)
    # Normalize the risk row to keep a long lease's small cap visible to the solver.
    scale = raw_cap if raw_cap > 0. else 1.
    constraints = np.vstack((harm / scale, -lower_availability * gain))
    solution = linprog(-exposure, A_ub=constraints, b_ub=(raw_cap / scale, -gain_target),
                       bounds=[(0., float(value)) for value in eligible], method="highs")
    if not solution.success and solution.status != 2:
        raise ValueError(f"the contextual service allocation did not solve: {solution.message}")

    if solution.success:
        weights = np.maximum(0., np.minimum(solution.x, eligible))
        raw = float(harm @ weights)
        if raw > raw_cap:
            weights *= nextafter(raw_cap / raw, 0.)
            raw = float(harm @ weights)
        availability = assignment * mean_available(raw, episodes)
        gain_lower = availability * float(gain @ weights)
        upper = lease_upper(raw, episodes, assignment)
        if gain_lower >= gain_target and upper <= harm_limit:
            return ContextualLease(dict(zip(bounds, weights.tolist(), strict=True)), gain_lower,
                                   availability * float(exposure @ weights), upper, True)
    return ContextualLease(dict.fromkeys(bounds, 0.), 0., 0., 0., False)
