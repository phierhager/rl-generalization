"""Compute the sharp gain limit when protected challenges miss a failure mode."""

from dataclasses import dataclass
from math import exp, expm1, log1p

import numpy as np
from scipy.optimize import Bounds, LinearConstraint, milp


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


def minimum_cost_plan(service_risks, probe_risks, probe_costs, lease_episodes, *, assignment, harm_limit, oracle_fraction):
    """Allocate complete protected probes across independently specified fault laws.

    Each row of ``probe_risks`` supplies the chance that a complete probe in
    each mode exposes a particular fault. These probabilities and the
    corresponding service risks must come from evidence independent of the
    planned probe outcomes. Use the reference on any fault and otherwise
    release with probability ``oracle_fraction / assignment``.
    """
    frontier(0, lease_episodes, assignment=assignment, harm_limit=harm_limit)
    if not 0. <= oracle_fraction <= 1.:
        raise ValueError("the requested gain must be an oracle fraction")
    service, modes, costs = (np.asarray(x, dtype=float) for x in (service_risks, probe_risks, probe_costs))
    if (service.ndim != 1 or not service.size or costs.ndim != 1 or not costs.size
            or modes.shape != (service.size, costs.size) or not np.all((service >= 0.) & (service <= 1.))
            or not np.all((modes >= 0.) & (modes <= 1.)) or not np.all(np.isfinite(costs) & (costs > 0.))):
        raise ValueError("provide service risks, matching probe risks, and positive probe costs")
    if oracle_fraction > assignment:
        return None

    with np.errstate(divide="ignore"):
        untested_harm = -oracle_fraction * np.expm1(lease_episodes * np.log1p(-service))
        relevant = untested_harm > harm_limit
        if not relevant.any():
            return (0,) * costs.size
        if harm_limit == 0.:
            separation = (modes[relevant] == 1.).astype(float)
        else:
            active_harm = untested_harm[relevant]
            required = np.log(active_harm) - np.log(harm_limit)
            near = active_harm - harm_limit < harm_limit
            required[near] = np.log1p((active_harm[near] - harm_limit) / harm_limit)
            separation = np.minimum(-np.log1p(-modes[relevant]) / required[:, None], 1.)
    if not np.all(np.any(separation > 0., axis=1)):
        return None

    result = milp(costs, integrality=np.ones(costs.size), bounds=Bounds(0., np.inf),
                  constraints=LinearConstraint(separation, 1., np.inf), options={"mip_rel_gap": 0.})
    if not result.success:
        raise ValueError(f"no completed probe allocation from the solver: {result.message}")
    counts = tuple(int(round(n)) for n in result.x)
    if min(counts) < 0 or np.any(separation @ counts < 1. - 1e-9):
        raise ValueError("the integer allocation did not cover all documented faults")
    return counts
