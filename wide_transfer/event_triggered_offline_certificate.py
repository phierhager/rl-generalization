"""Verify a frozen policy with a bounded number of public-history interventions."""

from dataclasses import dataclass

import numpy as np

from wide_transfer.sparse_intervention_certificate import estimate


@dataclass(frozen=True)
class Evidence:
    gain_lower: float
    harm_upper: float
    max_weight: float
    exposure_lower: float | None = None
    conditional_harm_upper: float | None = None


def validate(payout, harm, logger, alternative, selected, *, max_changes, minimum, alpha=.05, conditional=False):
    """The caller supplies a pathwise limit and a support bound for its frozen policy.

    Selectors act before observing the current action or outcome. They can depend on the
    logged public history, including previous commands. Validate on independent episodes.
    """
    payout, harm, logger, alternative, selected = (np.asarray(value) for value in
                                                   (payout, harm, logger, alternative, selected))
    if (logger.ndim != 2 or logger.shape != alternative.shape or selected.shape != logger.shape
            or selected.dtype.kind != 'b' or payout.shape != (len(logger),) or harm.shape != payout.shape
            or len(payout) < 2):
        raise ValueError('each logged decision needs its selection flag and action propensities')
    if (type(max_changes) is not int or not 0 <= max_changes <= logger.shape[1]
            or np.any(selected.sum(axis=1) > max_changes) or not 0 < minimum <= 1. or not 0 < alpha < 1.
            or not np.all((minimum <= logger[selected]) & (logger[selected] <= 1.))
            or not np.all((0. <= alternative[selected]) & (alternative[selected] <= 1.))
            or not np.all((0. <= payout) & (payout <= 1.)) or not np.all((harm == 0) | (harm == 1))):
        raise ValueError('the observed log must obey the supported propensity and bounded outcome contract')
    try:
        maximum = float(minimum)**(-max_changes)
    except OverflowError as error:
        raise ValueError('the propensity floor gives an unbounded trajectory envelope') from error
    weights = np.ones(logger.shape)
    weights[selected] = alternative[selected]/logger[selected]
    joint = weights.prod(axis=1)
    if not np.isfinite(maximum) or not np.all(joint <= maximum*(1.+1e-12)):
        raise ValueError('the trajectory weighting exceeds its declared pathwise envelope')
    tail = alpha / (4 if conditional else 2)
    gain, uncertainty = estimate((joint-1)*payout, maximum/2, tail)
    harm_mean, margin = estimate(joint*harm, maximum/2, tail)
    lower = max(-1., min(1., gain-uncertainty)) if max_changes else 0.
    result = Evidence(lower, min(1., harm_mean+margin), maximum)
    if not conditional:
        return result
    exposed = joint * selected.any(axis=1)
    mass, slack = estimate(exposed, maximum/2, tail)
    mass_lower = max(0., min(1., mass-slack))
    joint_harm, slack = estimate(exposed*harm, maximum/2, tail)
    exposure_risk = min(1., (joint_harm+slack)/mass_lower) if mass_lower else None
    return Evidence(result.gain_lower, result.harm_upper, maximum, mass_lower, exposure_risk)
