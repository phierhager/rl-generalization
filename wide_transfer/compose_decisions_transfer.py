"""Compose independently learned interventions and audit their complete rollout."""

from random import Random

from wide_transfer.fixed_disagreement_audit import record
from wide_transfer.observed_decision_transfer import choose as single_choice, controller as insert_decision
from wide_transfer.triggered_audit_transfer import CLOCK, PHASES, first_disagreement_gate


ARMS = ("single_feedback", "composed_feedback")


def choose(evidence):
    primary = single_choice(evidence)["observed_feedback"]
    if primary is None:
        return dict.fromkeys(ARMS)
    times = sorted({key[0] for key in evidence if key is not None and key[0] != primary[0]})
    extras = []
    for time in times:
        restricted = {key: trials for key, trials in evidence.items() if key is None or key[0] == time}
        decision = single_choice(restricted)["observed_feedback"]
        if decision is not None:
            extras.append(decision)
    return dict(zip(ARMS, ((primary,), tuple(sorted([primary, *extras]))), strict=True))


def controller(reference, plan):
    """Apply each fitted intervention while advancing the reference on observed history."""
    for decision in plan or ():
        reference = insert_decision(reference, decision)
    return reference


def audit(environment, reference, plan, seed, enforced_floor, score):
    if plan is None:
        return {}
    limit = environment.spent + CLOCK[1] * (environment.interface.horizon + 1)
    log = record(environment, reference, controller(reference, plan), CLOCK[1], limit, f"audit:{seed}",
                 enforced_floor, scored_return=score)
    if log is None:
        raise ValueError("the composed policy audit exceeded its reserved allowance")
    sampled = Random(f"audit-checkpoint:{seed}").randrange(*CLOCK)
    gates = {}
    for phase, count in zip(PHASES, (sampled, len(log)), strict=True):
        prefix = log[:count]
        gates[phase] = dict(time=prefix[-1].finished, disagreement=sum(item.disagreement for item in prefix),
                            **first_disagreement_gate(prefix, environment.interface.fixed_retreat))
    return gates
