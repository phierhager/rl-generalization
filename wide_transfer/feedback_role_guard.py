"""Challenge time generalization before auditing the complete proposed policy."""

from online_split_audit import lower_mean
from wide_transfer.core import episode
from wide_transfer.decision_guard import DecisionGuard
from wide_transfer.decision_switch_audit import changed_decision
from wide_transfer.envelope_learner import DeadlineController
from wide_transfer.feedback_composition import compile_program, followup_program
from wide_transfer.feedback_composition_guard import guarded_policy as previous_guard, qualify as previous_qualify
from wide_transfer.feedback_role_scope import compile_guard, evidence_records, fit, lease
from wide_transfer.fixed_disagreement_audit import record
from wide_transfer.guarded_transfer import SCOPE_EPISODES, SCOPE_REPEATS
from wide_transfer.monitored_composition_transfer import MONITOR_TAIL, TOTAL
from wide_transfer.scope_shift_monitor import audit_scope
from wide_transfer.transport_learner import CheckedTrials
from wide_transfer.triggered_audit_transfer import first_disagreement_gate


ARMS = ('time_scope', 'cue_role_scope')
ROLE_TRIALS = 12
MINIMUM_ADDITIONAL = 3


def guarded_policy(reference, ticket, horizon):
    if ticket is None or not followup_program(ticket[0]):
        return previous_guard(reference, ticket, horizon)
    return compile_guard(reference, ticket, horizon)


def fit_guard(world, augmented, reference, program, limit, floor, score):
    horizon = world.interface.horizon
    proposed = compile_program(reference, program, horizon)
    unscoped = DeadlineController(DecisionGuard(proposed, proposed, horizon, {}, True))
    checked = CheckedTrials(augmented)
    samples = []
    for _ in range(SCOPE_EPISODES):
        trial = episode(checked, limit, unscoped)
        samples.append((trial, score(trial)))
    known = fit(samples, reference, proposed, floor, SCOPE_REPEATS)
    tickets = tuple(lease(program, known, share) for share in (False, True))
    challenge = []
    if known.roles:
        strict, broader = (guarded_policy(reference, ticket, horizon) for ticket in tickets)
        world.environment.set_challenge(True)
        try:
            for _ in range(ROLE_TRIALS):
                trial = episode(checked, limit, broader)
                challenge.append((trial, score(trial)))
        finally:
            world.environment.set_challenge(False)
        extra = sum(changed_decision(trial, strict) for trial, _ in challenge)
    else:
        extra = 0
    supported = extra >= MINIMUM_ADDITIONAL and min(value for _, value in challenge) >= floor
    receipt = dict(scope=evidence_records(samples), challenge=evidence_records(challenge),
                   extra_changes=extra, supported=supported)
    return tickets, receipt


def qualify(world, augmented, reference, program, count, seed, floor, score, arm):
    if arm not in ARMS:
        raise ValueError('choose a registered scope comparison arm')
    if not followup_program(program):
        return (*previous_qualify(world, augmented, reference, program, count, seed, floor, score), None)
    horizon = world.interface.horizon
    limit = world.spent + count * (horizon + 1)
    if limit > TOTAL:
        return None, None, None, None, None
    if count <= SCOPE_EPISODES + ROLE_TRIALS:
        raise ValueError('reserve independent evidence for the complete scope controller')
    tickets, fit_receipt = fit_guard(world, augmented, reference, program, limit, floor, score)
    selected = tickets[arm == ARMS[1] and fit_receipt['supported']]
    baseline = guarded_policy(reference, None, horizon)
    candidate = guarded_policy(reference, selected, horizon)
    logged = []

    def capture(trial):
        logged.append(trial)
        return score(trial)

    log = record(augmented, baseline, candidate, count - SCOPE_EPISODES - len(fit_receipt['challenge']),
                 limit, seed, floor, scored_return=capture)
    if log is None or len(log) != len(logged):
        raise ValueError('the cue guard exceeded its independent audit reserve')
    gate = first_disagreement_gate(log, floor)
    time, roles, _, shared = selected[1]
    proof = dict(scope_episodes=SCOPE_EPISODES, scope_losses=sum(record[-1] < floor for record in fit_receipt['scope']),
                 scope=len({entry[:2] for entry in time}), audit_episodes=len(log),
                 audit_disagreements=sum(item.disagreement for item in log), **gate)
    fit_receipt.update(shared=shared, permitted_roles=len(roles), selected=selected)
    if not gate['approved']:
        return None, None, proof, None, fit_receipt
    positive = [item.value for item in log if item.candidate]
    withdrawals = sum(candidate.base.withdrawal(trial) is not None
                      for item, trial in zip(log, logged, strict=True) if item.candidate)
    return selected, lower_mean(positive, MONITOR_TAIL), proof, audit_scope(len(positive), withdrawals), fit_receipt
