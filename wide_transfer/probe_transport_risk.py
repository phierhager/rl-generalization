"""Bound first-harm deployment risk when probe outcomes can differ from live outcomes."""

from math import isfinite


def lease_risk(live_probability, relative_live_risk):
    """Worst-case probability that the first observed harm is operational.

    At every pre-episode history, the live role is assigned with the given
    probability. The raw live harm probability is at most relative_live_risk
    times the raw probe harm probability. A raw loss ends the lease, including
    when it occurs in a probe.
    """
    if not 0 <= live_probability <= 1 or not isfinite(relative_live_risk) or relative_live_risk < 0:
        raise ValueError("provide a valid assignment probability and a finite upper risk ratio")
    if relative_live_risk == 0.:
        return 0.
    numerator = live_probability * relative_live_risk
    return numerator / (1. - live_probability + numerator)


def maximum_live_probability(risk_limit, relative_live_risk, leases):
    """Allocate a marginal raw operational harm budget across leases."""
    if (not 0 < risk_limit < 1 or not isfinite(relative_live_risk) or relative_live_risk < 0
            or type(leases) is not int or leases < 1):
        raise ValueError("provide a finite probe transport ratio and a positive lease budget")
    each = risk_limit / leases
    return each / (relative_live_risk * (1. - each) + each)
