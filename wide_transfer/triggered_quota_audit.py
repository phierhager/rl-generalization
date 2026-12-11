"""Collect preassigned policy quotas only when the policies disagree."""

from dataclasses import dataclass
from random import Random

from wide_transfer.core import episode
from wide_transfer.decision_switch_audit import changed_decision
from wide_transfer.envelope_learner import DeadlineController
from wide_transfer.exploration_gate_development import permits_exploration
from wide_transfer.transport_learner import CheckedTrials, EnvelopeBreach


@dataclass(frozen=True)
class QuotaAudit:
    resets: int
    disagreements: int
    shared: tuple[float, ...]
    candidate: tuple[float, ...]
    incumbent: tuple[float, ...]
    complete: bool
    interactions: int


def record(environment, incumbent, candidate, resets, counts, limit, seed, enforced_floor, scored_return=None):
    """Reserve a fixed number of resets before collecting randomized outcomes.

    The counts are for incumbent and candidate outcomes, in that order. The
    assignment order is independent of the histories. Both policies take
    the same commands until their first disagreement, so the next assignment
    can be chosen before reset and spent only on a disagreement. Keep counting
    shared and divergent histories through the full horizon of the audit.
    """
    if (type(resets) is not int or resets < 1 or len(counts) != 2
            or any(type(count) is not int or count < 1 for count in counts) or sum(counts) > resets):
        raise ValueError('provide two positive comparison quotas within the fixed reset count')
    interface = environment.interface
    start = environment.spent
    if not permits_exploration(interface, enforced_floor) or start + resets * (interface.horizon + 1) > limit:
        return None
    policies = tuple(policy if isinstance(policy, DeadlineController) else DeadlineController(policy)
                     for policy in (incumbent, candidate))
    if any(policy.fallback != interface.fallback for policy in policies):
        raise ValueError('both policies must use the independently verified retreat')
    order = [0] * counts[0] + [1] * counts[1]
    Random(seed).shuffle(order)
    needed = iter(order)
    next_branch = next(needed)
    world = CheckedTrials(environment)
    blocked = environment.blocked
    shared, changed = [], ([], [])
    disagreements = 0
    for _ in range(resets):
        branch = 0 if next_branch is None else next_branch
        trial = episode(world, limit, policies[branch])
        if (not trial.trace or not trial.trace[-1][2].done or trial.returned < interface.fixed_retreat
                or environment.blocked != blocked):
            raise EnvelopeBreach
        value = trial.returned if scored_return is None else scored_return(trial)
        if not 0. <= value <= 1.:
            raise ValueError('the protected raw outcome must be in [0, 1]')
        if changed_decision(trial, policies[1 - branch]):
            disagreements += 1
            if next_branch is not None:
                changed[branch].append(value)
                next_branch = next(needed, None)
        else:
            shared.append(value)
    return QuotaAudit(resets, disagreements, tuple(shared), tuple(changed[1]), tuple(changed[0]),
                      next_branch is None, environment.spent - start)
