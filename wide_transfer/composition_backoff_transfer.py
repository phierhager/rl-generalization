"""Screen a composition for an observed joint loss and retain its simpler alternative."""

from random import Random

from wide_transfer.compose_decisions_transfer import controller
from wide_transfer.core import episode
from wide_transfer.fixed_disagreement_audit import record
from wide_transfer.transport_learner import CheckedTrials
from wide_transfer.triggered_audit_transfer import CLOCK, PHASES, first_disagreement_gate


ARMS = ("composition_only", "stress_test_backoff")
MAX_STRESS = 16
MIN_AUDIT_EPISODES = 310
EARLY_FIRST = MIN_AUDIT_EPISODES + MAX_STRESS


def stress(environment, reference, plan, score):
    """Use at most sixteen protected resets and stop on the first raw loss."""
    if plan is None or len(plan) < 2:
        return ()
    world = CheckedTrials(environment)
    limit = world.spent + MAX_STRESS * (world.interface.horizon + 1)
    floor = world.interface.fixed_retreat
    policy = controller(reference, plan)
    evidence = []
    for _ in range(MAX_STRESS):
        trial = episode(world, limit, policy)
        payout = score(trial)
        if trial.returned < floor or not 0 <= payout <= 1:
            raise ValueError("the stress rollout violated the paid floor or raw payout limits")
        evidence.append(payout)
        if payout < floor:
            break
    return tuple(evidence)


def checkpoints(seed, stress_count):
    """Precommit the shared total count and charge screening before the audit."""
    if type(stress_count) is not int or not 0 <= stress_count <= MAX_STRESS:
        raise ValueError("stress costs must fit the reserved complete episodes")
    sampled = Random(f"audit-checkpoint:{seed}").randrange(EARLY_FIRST, CLOCK[1])
    return sampled - stress_count, CLOCK[1] - stress_count


def audit(environment, reference, plan, seed, stress_count, enforced_floor, score):
    if plan is None:
        return {}
    counts = checkpoints(seed, stress_count)
    limit = environment.spent + counts[-1] * (environment.interface.horizon + 1)
    log = record(environment, reference, controller(reference, plan), counts[-1], limit, f"audit:{seed}",
                 enforced_floor, scored_return=score)
    if log is None:
        raise ValueError("the independently reserved audit could not be completed")
    gates = {}
    for phase, count in zip(PHASES, counts, strict=True):
        prefix = log[:count]
        gates[phase] = dict(time=prefix[-1].finished, audit_episodes=count, disagreement=sum(item.disagreement for item in prefix),
                            **first_disagreement_gate(prefix, environment.interface.fixed_retreat))
    return gates
