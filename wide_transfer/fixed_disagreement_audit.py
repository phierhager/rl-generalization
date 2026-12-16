"""Record a fixed-size protected audit of two public controllers."""

from dataclasses import dataclass
from random import Random

from wide_transfer.core import episode
from wide_transfer.decision_switch_audit import changed_decision
from wide_transfer.envelope_learner import DeadlineController
from wide_transfer.exploration_gate_development import permits_exploration
from wide_transfer.offline_displacement import DisagreementAudit
from wide_transfer.transport_learner import CheckedTrials, EnvelopeBreach


@dataclass(frozen=True)
class AuditEpisode:
    candidate: bool
    disagreement: bool
    value: float
    paid: float
    finished: int


def record(environment, reference, candidate, trials, limit, seed, enforced_floor, scored_return=None):
    """Collect independent complete episodes before conditional certification.

    The episode controllers are fixed and deterministic given public history.
    Choosing the branch before reset has the same distribution as randomizing
    at the first disagreement because earlier actions agree. The caller
    supplies the independently established exploration floor and can retain
    its existing paid-outcome ledger around the source environment.
    """
    if type(trials) is not int or trials <= 0:
        raise ValueError("provide a positive fixed audit sample count")
    interface = environment.interface
    cap = interface.horizon + 1
    if not permits_exploration(interface, enforced_floor) or environment.spent + trials * cap > limit:
        return None
    policies = tuple(policy if isinstance(policy, DeadlineController) else DeadlineController(policy)
                     for policy in (reference, candidate))
    if any(policy.fallback != interface.fallback for policy in policies):
        raise ValueError("both controllers must use the observed deterministic retreat")

    world = CheckedTrials(environment)
    blocked = environment.blocked
    random = Random(seed)
    recorded = []
    for _ in range(trials):
        branch = random.getrandbits(1)
        trial = episode(world, limit, policies[branch])
        if trial.returned < interface.fixed_retreat or environment.blocked != blocked:
            raise EnvelopeBreach
        value = trial.returned if scored_return is None else scored_return(trial)
        if not 0 <= value <= 1:
            raise ValueError("the independent audit outcome must be in [0, 1]")
        recorded.append(AuditEpisode(bool(branch), changed_decision(trial, policies[1 - branch]), value,
                                     trial.returned, environment.spent))
    return tuple(recorded)


def triggered(records):
    returns = ([], [])
    for item in records:
        if item.disagreement:
            returns[item.candidate].append(item.value)
    return DisagreementAudit(len(records), tuple(returns[1]), tuple(returns[0]))


def collect(environment, reference, candidate, trials, limit, seed, enforced_floor):
    records = record(environment, reference, candidate, trials, limit, seed, enforced_floor)
    return triggered(records) if records is not None else None
