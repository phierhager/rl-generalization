"""Compute the sharp gain limit when protected challenges miss a failure mode."""

from dataclasses import dataclass
from math import exp, expm1, log1p


@dataclass(frozen=True)
class Frontier:
    least_favorable_episode_risk: float
    harm_per_safe_world_release: float
    safe_world_release_upper: float
    safe_world_oracle_fraction_upper: float


def frontier(ordinary_probes, lease_episodes, *, assignment, harm_limit):
    """Bound delivered gain when only ordinary probes can reveal a hidden fault.

    Up to ``ordinary_probes`` independent protected trials can expose the fault
    before release. Other evidence coincides with the safe world. In the safe
    world the released policy achieves oracle gain. In the adverse world a
    fixed service schedule gives ``lease_episodes`` independent opportunities
    until withdrawal on the first fault, with independent operational labels.
    """
    if (type(ordinary_probes) is not int or ordinary_probes < 0
            or type(lease_episodes) is not int or lease_episodes < 1
            or not 0. < assignment <= 1. or not 0. <= harm_limit <= 1.):
        raise ValueError("provide valid trial counts, role frequency, and harm limit")

    if ordinary_probes:
        ratio = ordinary_probes / lease_episodes
        log_survival = -log1p(1. / ratio)
        adverse_risk = -expm1(log_survival / lease_episodes)
        missed_fault_then_loss = exp(ratio * log_survival) / (1. + ratio)
    else:
        adverse_risk = 1.
        missed_fault_then_loss = 1.

    harm = assignment * missed_fault_then_loss
    release = 1. if harm <= harm_limit else harm_limit / harm
    return Frontier(adverse_risk, harm, release, assignment * release)


def minimum_probes(lease_episodes, *, assignment, harm_limit, oracle_fraction):
    """Find the first finite probe count that permits the requested gain."""
    if not 0. <= oracle_fraction <= 1.:
        raise ValueError("the requested gain must be an oracle fraction")

    def feasible(probes):
        limit = frontier(probes, lease_episodes, assignment=assignment, harm_limit=harm_limit)
        return limit.safe_world_oracle_fraction_upper >= oracle_fraction

    if feasible(0):
        return 0
    if oracle_fraction > assignment or harm_limit == 0.:
        return None

    lower, upper = 0, 1
    while not feasible(upper):
        lower, upper = upper, upper * 2
    while upper - lower > 1:
        midpoint = (lower + upper) // 2
        if feasible(midpoint):
            upper = midpoint
        else:
            lower = midpoint
    return upper
