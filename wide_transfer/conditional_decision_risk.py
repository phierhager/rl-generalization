"""Enforce conditional harm using the same exposure probability in both terms."""

import numpy as np
from scipy.optimize import linprog


def risk_margin(exposure_lower, exposure_upper, conditional_upper, risk):
    """Return the sharp upper margin for each rectangular confidence region."""
    lower, upper, harm = (np.asarray(values, dtype=float) for values in (exposure_lower, exposure_upper, conditional_upper))
    if (lower.shape != upper.shape or lower.shape != harm.shape or not np.isfinite([lower, upper, harm]).all()
            or not np.all((0 <= lower) & (lower <= upper) & (upper <= 1))
            or not np.all((0 <= harm) & (harm <= 1)) or not 0 < risk < 1):
        raise ValueError("provide aligned exposure and conditional loss bounds")
    excess = harm - risk
    return np.maximum(lower * excess, upper * excess)


def maximize_disagreement(gain_lower, exposure_lower, exposure_upper, conditional_upper, gain_target, risk):
    """Optimize a reset-time mixture with an independently verified safe reference.

    Inputs are simultaneous bounds for precommitted candidates. The returned
    weights start with the reference, which has zero harm and displacement.
    All candidate harm occurs after disagreement with that reference, so the
    conditional constraint also bounds marginal harm at the same limit.
    """
    margins = risk_margin(exposure_lower, exposure_upper, conditional_upper, risk)
    gain, lower = np.asarray(gain_lower, dtype=float), np.asarray(exposure_lower, dtype=float)
    if (gain.ndim != 1 or not gain.size or gain.shape != lower.shape
            or not np.all((-1 <= gain) & (gain <= lower)) or not 0 < gain_target <= 1):
        raise ValueError("provide a valid baseline-relative gain bound for each candidate")
    gain, lower, margins = (np.r_[0., values] for values in (gain, lower, margins))
    solution = linprog(-lower, A_ub=[-gain, margins], b_ub=[-gain_target, 0.], A_eq=[np.ones(gain.size)],
                       b_eq=[1.], bounds=(0., 1.), method="highs")
    if solution.status == 2:
        return None
    if not solution.success:
        raise ValueError(f"conditional-risk mixture optimization failed: {solution.message}")
    weights = solution.x / solution.x.sum()
    # Recheck the returned distribution to keep solver tolerances out of release.
    if np.any(weights < 0.) or weights @ gain < gain_target or weights @ margins > 0.:
        return None
    return weights
