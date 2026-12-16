"""Collect complete protected trials through the first independently valid prefix."""

from random import Random

from wide_transfer.core import episode
from wide_transfer.decision_switch_audit import changed_decision
from wide_transfer.envelope_learner import DeadlineController
from wide_transfer.exploration_gate_development import permits_exploration
from wide_transfer.fixed_disagreement_audit import AuditEpisode
from wide_transfer.protected_prefix_evidence import PrefixGate
from wide_transfer.transport_learner import CheckedTrials, EnvelopeBreach


def record_until(environment, reference, candidate, trials, limit, seed, enforced_floor, alpha, scored_return=None):
    """Use the fixed audit's assignment stream, protection and charged reset limit."""
    if type(trials) is not int or trials <= 0:
        raise ValueError('provide a positive maximum audit sample count')
    interface = environment.interface
    if not permits_exploration(interface, enforced_floor) or environment.spent + trials * (interface.horizon + 1) > limit:
        return None
    policies = tuple(policy if isinstance(policy, DeadlineController) else DeadlineController(policy)
                     for policy in (reference, candidate))
    if any(policy.fallback != interface.fallback for policy in policies):
        raise ValueError('both controllers must use the observed deterministic retreat')
    world = CheckedTrials(environment)
    blocked = environment.blocked
    rng = Random(seed)
    samples = []
    gate = PrefixGate(interface.fixed_retreat, alpha)
    for _ in range(trials):
        branch = rng.getrandbits(1)
        trial = episode(world, limit, policies[branch])
        if trial.returned < interface.fixed_retreat or environment.blocked != blocked:
            raise EnvelopeBreach
        raw = trial.returned if scored_return is None else scored_return(trial)
        different = changed_decision(trial, policies[1 - branch])
        last = AuditEpisode(bool(branch), different, raw, trial.returned, environment.spent)
        samples.append(last)
        if gate.add(last):
            break
    return tuple(samples)
