"""Fit scope and certify the entire feedback controller on independent trials."""

from online_split_audit import lower_mean
from wide_transfer.core import episode
from wide_transfer.decision_guard import DecisionGuard, observed_changes, observed_scope
from wide_transfer.envelope_learner import DeadlineController
from wide_transfer.event_timed_guard import guarded_policy as guarded_previous, qualify as qualify_previous
from wide_transfer.event_timed_repair import EventDecision
from wide_transfer.feedback_composition import FollowupDecision, compile_program, followup_program
from wide_transfer.fixed_disagreement_audit import record
from wide_transfer.guarded_transfer import SCOPE_EPISODES, SCOPE_REPEATS
from wide_transfer.local_repeat_repair import RepetitionRecourse
from wide_transfer.monitored_composition_transfer import MONITOR_TAIL, TOTAL
from wide_transfer.scope_shift_monitor import audit_scope
from wide_transfer.transport_learner import CheckedTrials
from wide_transfer.triggered_audit_transfer import first_disagreement_gate


def guarded_policy(reference, lease, horizon):
    if lease is None or not followup_program(lease[0]):
        return guarded_previous(reference, lease, horizon)
    program, scope = lease
    allowed = {(remaining, action): readings for remaining, action, readings in scope}
    candidate = compile_program(reference, program, horizon)
    return DeadlineController(DecisionGuard(reference, candidate, horizon, allowed, True))


def qualify(world, augmented, reference, program, count, seed, floor, score):
    if not followup_program(program):
        return qualify_previous(world, augmented, reference, program, count, seed, floor, score)
    horizon = world.interface.horizon
    limit = world.spent + count * (horizon + 1)
    if limit > TOTAL:
        return None, None, None, None
    if count <= SCOPE_EPISODES:
        raise ValueError('keep separate protected scope and policy evidence')
    proposed = compile_program(reference, program, horizon)
    unscoped = DeadlineController(DecisionGuard(proposed, proposed, horizon, {}, True))
    checked = CheckedTrials(augmented)
    scope_trials = []
    for _ in range(SCOPE_EPISODES):
        trial = episode(checked, limit, unscoped)
        scope_trials.append((observed_changes(trial, reference), score(trial)))
    known = observed_scope(scope_trials, floor, SCOPE_REPEATS)
    lease = program, tuple((time, action, tuple(sorted(cues))) for (time, action), cues in sorted(known.items()))
    baseline, candidate = (guarded_policy(reference, option, horizon) for option in (None, lease))
    logged = []

    def capture(trial):
        logged.append(trial)
        return score(trial)

    log = record(augmented, baseline, candidate, count - SCOPE_EPISODES, limit, seed, floor, scored_return=capture)
    if log is None or len(logged) != len(log):
        raise ValueError('feedback composition exceeded the independent audit reserve')
    gate = first_disagreement_gate(log, floor)
    proof = dict(scope_episodes=len(scope_trials), scope_losses=sum(value < floor for _, value in scope_trials),
                 scope=len(known), audit_episodes=len(log), audit_disagreements=sum(item.disagreement for item in log), **gate)
    if not gate['approved']:
        return None, None, proof, None
    positive = [item.value for item in log if item.candidate]
    withdrawals = sum(candidate.base.withdrawal(trial) is not None
                      for item, trial in zip(log, logged, strict=True) if item.candidate)
    return lease, lower_mean(positive, MONITOR_TAIL), proof, audit_scope(len(positive), withdrawals)


def feedback_used(policy, trial):
    proposal = policy.base.proposal.base
    if not isinstance(proposal, FollowupDecision):
        return 0, False, False
    predecessor = proposal.base.base
    context = policy.base.start(trial.observation)
    followups, event, recourse = 0, False, False
    for remaining, action, outcome in trial.trace:
        allowed, _, withdrawn = policy.base.choice(context)
        if allowed == action and not withdrawn:
            cue = context.proposal
            followups += proposal.replacement(cue, remaining) == action
            if isinstance(predecessor, EventDecision):
                event = event or predecessor.replacement(cue.base, remaining) == action
            elif isinstance(predecessor, RepetitionRecourse):
                recourse = recourse or predecessor.replacement(cue.base, remaining) == action
        context = policy.base.advance(context, action, outcome.observation)
    return followups, event, recourse
