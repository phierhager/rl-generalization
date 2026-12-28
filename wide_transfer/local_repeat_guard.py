"""Fit a cue scope and independently certify the exact policy with recourse."""

from random import Random

from online_split_audit import lower_mean
from wide_transfer.core import episode
from wide_transfer.decision_guard import DecisionGuard, observed_changes, observed_scope
from wide_transfer.envelope_learner import DeadlineController
from wide_transfer.fixed_disagreement_audit import record
from wide_transfer.guarded_transfer import ARMS as GUARD_ARMS, SCOPE_EPISODES, SCOPE_REPEATS
from wide_transfer.local_repeat_repair import RepetitionRecourse, compile_program
from wide_transfer.monitored_composition_transfer import MONITOR_TAIL, TOTAL
from wide_transfer.scope_shift_monitor import audit_scope, qualify_with_scope
from wide_transfer.transport_learner import CheckedTrials
from wide_transfer.triggered_audit_transfer import first_disagreement_gate


def guarded_policy(reference, lease, horizon):
    program, scope = lease if lease is not None else (None, ())
    allowed = {(remaining, action): readings for remaining, action, readings in scope}
    return DeadlineController(DecisionGuard(reference, compile_program(reference, program), horizon, allowed, True))


def qualify(world, augmented, reference, program, count, seed, floor, score):
    if program is None or program[1] is None:
        plan = program[0] if program is not None else None
        lease, anchor, proof, scope = qualify_with_scope(world, augmented, reference, plan, count, seed, floor, GUARD_ARMS[1], score)
        wrapped = (program, lease[1]) if lease is not None else None
        return wrapped, anchor, proof, scope
    horizon = world.interface.horizon
    if world.spent + count * (horizon + 1) > TOTAL:
        return None, None, None, None
    if count <= SCOPE_EPISODES:
        raise ValueError('keep separate trials for scope fitting and policy verification')
    proposed = compile_program(reference, program)
    observed = DeadlineController(DecisionGuard(proposed, proposed, horizon, {}, True))
    limit = world.spent + count * (horizon + 1)
    checked = CheckedTrials(augmented)
    scope_trials = []
    for _ in range(SCOPE_EPISODES):
        trial = episode(checked, limit, observed)
        scope_trials.append((observed_changes(trial, reference), score(trial)))
    known = observed_scope(scope_trials, floor, SCOPE_REPEATS)
    lease = program, tuple((time, action, tuple(sorted(cues))) for (time, action), cues in sorted(known.items()))
    baseline, candidate = (guarded_policy(reference, option, horizon) for option in (None, lease))
    audited = []

    def capture(trial):
        audited.append(trial)
        return score(trial)

    log = record(augmented, baseline, candidate, count - SCOPE_EPISODES, limit, seed, floor, scored_return=capture)
    if log is None or len(audited) != len(log):
        raise ValueError('the local repair consumed its independent audit reserve')
    gate = first_disagreement_gate(log, floor)
    proof = dict(scope_episodes=len(scope_trials), scope_losses=sum(value < floor for _, value in scope_trials), scope=len(known),
                 audit_episodes=len(log), audit_disagreements=sum(item.disagreement for item in log), **gate)
    if not gate['approved']:
        return None, None, proof, None
    selected = [item.value for item in log if item.candidate]
    withdrawal = sum(candidate.base.withdrawal(trial) is not None
                     for item, trial in zip(log, audited, strict=True) if item.candidate)
    return lease, lower_mean(selected, MONITOR_TAIL), proof, audit_scope(len(selected), withdrawal)


def recourse_used(guard, trial):
    proposed = guard.base.proposal.base
    if not isinstance(proposed, RepetitionRecourse):
        return False
    context = guard.base.start(trial.observation)
    for remaining, action, outcome in trial.trace:
        replacement = proposed.replacement(context.proposal, remaining)
        if not context.withdrawn and replacement == action:
            return True
        context = guard.base.advance(context, action, outcome.observation)
    return False
