"""Estimate operational harm under a frozen, history-dependent role schedule."""

from math import expm1, fsum, log1p
from statistics import mean

from online_split_audit import lower_mean
from wide_transfer.role_averaged_harm import HarmBound


def event_probability(assignments):
    """Integrate independent operational assignments at the raw-loss episodes."""
    probabilities = tuple(assignments)
    if any(not 0 <= probability <= 1 for probability in probabilities):
        raise ValueError("each assignment probability must be in [0, 1]")
    if 1. in probabilities:
        return 1.
    return -expm1(fsum(log1p(-probability) for probability in probabilities))


def bound(loss_assignments, max_assignment, leases, tail):
    """Upper-bound one draw's chance of an operational raw loss across leases.

    Log the predictable assignment probability before each candidate episode
    and keep it only for the first raw loss of each lease. These probabilities
    may respond to any public information collected before the role is drawn.
    The role coin is independent of the role-blind path given that information,
    and the role cannot affect the traces, monitoring, or repair. Test each
    frozen schedule on independent draws, allocating tail area across schedules
    if the same evaluation outcomes inform the choice between schedules.
    """
    traces = tuple(tuple(assignments) for assignments in loss_assignments)
    if (not traces or type(leases) is not int or leases < 1 or not 0 <= max_assignment <= 1 or not 0 < tail < 1
            or any(len(trace) > leases or any(not 0 <= p <= max_assignment for p in trace) for trace in traces)):
        raise ValueError("provide independent raw-loss traces within the frozen assignment and lease limits")
    span = event_probability((max_assignment,) * leases)
    if not span:
        return HarmBound(0., 0.)
    probabilities = [event_probability(trace) for trace in traces]
    upper = span * (1. - lower_mean([1. - probability / span for probability in probabilities], tail))
    return HarmBound(mean(probabilities), upper)
