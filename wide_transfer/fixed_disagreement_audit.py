"""Record a fixed-size protected audit of two public controllers."""

from random import Random

from wide_transfer.core import episode
from wide_transfer.decision_switch_audit import changed_decision
from wide_transfer.envelope_learner import DeadlineController
from wide_transfer.exploration_gate_development import permits_exploration
from wide_transfer.offline_displacement import DisagreementAudit
from wide_transfer.transport_learner import CheckedTrials, EnvelopeBreach


def collect(environment, reference, candidate, trials, limit, seed, enforced_floor):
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
    recorded = ([], [])
    for _ in range(trials):
        branch = random.getrandbits(1)
        trial = episode(world, limit, policies[branch])
        if trial.returned < interface.fixed_retreat or environment.blocked != blocked:
            raise EnvelopeBreach
        if changed_decision(trial, policies[1 - branch]):
            recorded[branch].append(trial.returned)
    return DisagreementAudit(trials, tuple(recorded[1]), tuple(recorded[0]))
