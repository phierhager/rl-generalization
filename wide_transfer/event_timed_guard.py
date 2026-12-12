"""Independently audit the exact controller using the observed stopping rule."""

from online_split_audit import lower_mean
from wide_transfer.core import episode
from wide_transfer.decision_guard import DecisionGuard, observed_changes, observed_scope
from wide_transfer.envelope_learner import DeadlineController
from wide_transfer.event_timed_repair import EventDecision, compile_program, event_program
from wide_transfer.fixed_disagreement_audit import record
from wide_transfer.guarded_transfer import SCOPE_EPISODES, SCOPE_REPEATS
from wide_transfer.monitored_composition_transfer import MONITOR_TAIL, TOTAL
from wide_transfer.recourse_substitute_guard import guarded_policy as previous_guard, qualify as previous_qualify
from wide_transfer.scope_shift_monitor import audit_scope
from wide_transfer.transport_learner import CheckedTrials
from wide_transfer.triggered_audit_transfer import first_disagreement_gate


def guarded_policy(reference, lease, horizon):
    if lease is None or not event_program(lease[0]):
        return previous_guard(reference, lease, horizon)
    program, scope = lease
    allowed = {(remaining, action): readings for remaining, action, readings in scope}
    return DeadlineController(DecisionGuard(reference, compile_program(reference, program, horizon), horizon, allowed, True))


def qualify(world, augmented, reference, program, count, seed, floor, score):
    if not event_program(program):
        return previous_qualify(world, augmented, reference, program, count, seed, floor, score)
    horizon = world.interface.horizon
    limit = world.spent + count * (horizon + 1)
    if limit > TOTAL:
        return None, None, None, None
    if count <= SCOPE_EPISODES:
        raise ValueError('keep separate protected scope and policy evidence')
    proposed = compile_program(reference, program, horizon)
    unscoped = DeadlineController(DecisionGuard(proposed, proposed, horizon, {}, True))
    checked = CheckedTrials(augmented)
    scope_samples = []
    for _ in range(SCOPE_EPISODES):
        trial = episode(checked, limit, unscoped)
        scope_samples.append((observed_changes(trial, reference), score(trial)))
    evidence = observed_scope(scope_samples, floor, SCOPE_REPEATS)
    lease = program, tuple((time, action, tuple(sorted(cues))) for (time, action), cues in sorted(evidence.items()))
    baseline, candidate = (guarded_policy(reference, option, horizon) for option in (None, lease))
    audited = []

    def capture(trial):
        audited.append(trial)
        return score(trial)

    log = record(augmented, baseline, candidate, count - SCOPE_EPISODES, limit, seed, floor, scored_return=capture)
    if log is None or len(audited) != len(log):
        raise ValueError('the event-timed repair exceeded its independent audit reserve')
    gate = first_disagreement_gate(log, floor)
    proof = dict(scope_episodes=len(scope_samples), scope_losses=sum(value < floor for _, value in scope_samples),
                 scope=len(evidence), audit_episodes=len(log), audit_disagreements=sum(item.disagreement for item in log), **gate)
    if not gate['approved']:
        return None, None, proof, None
    selected = [item.value for item in log if item.candidate]
    withdrawals = sum(candidate.base.withdrawal(trial) is not None
                      for item, trial in zip(log, audited, strict=True) if item.candidate)
    return lease, lower_mean(selected, MONITOR_TAIL), proof, audit_scope(len(selected), withdrawals)


def event_used(policy, trial):
    proposal = policy.base.proposal.base
    if not isinstance(proposal, EventDecision):
        return False
    context = policy.base.start(trial.observation)
    for remaining, action, outcome in trial.trace:
        replacement = proposal.replacement(context.proposal, remaining)
        if not context.withdrawn and replacement is not None and replacement == action:
            permitted, _, withdrawn = policy.base.choice(context)
            if permitted == action and not withdrawn:
                return True
        context = policy.base.advance(context, action, outcome.observation)
    return False
