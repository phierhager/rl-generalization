"""Qualify a scoped repair with a logged, adaptively assigned protected audit."""

from dataclasses import asdict, astuple

from online_split_audit import lower_mean
from wide_transfer.core import episode
from wide_transfer.decision_guard import DecisionGuard, observed_changes, observed_scope
from wide_transfer.envelope_learner import DeadlineController
from wide_transfer.feedback_composition import compile_program, followup_program
from wide_transfer.feedback_role_guard import ARMS as SCOPE_ARMS, ROLE_TRIALS, fit_guard, guarded_policy
from wide_transfer.fixed_disagreement_audit import AuditEpisode
from wide_transfer.gain_allocation import AuditTrace, collect, verify
from wide_transfer.guarded_transfer import SCOPE_EPISODES, SCOPE_REPEATS
from wide_transfer.monitored_composition_transfer import MONITOR_TAIL, TOTAL
from wide_transfer.protected_prefix_evidence import event_upper
from wide_transfer.protected_prefix_repair import AUDIT_TAIL
from wide_transfer.scope_shift_monitor import CALIBRATION_TAIL, ScopeAudit
from wide_transfer.transport_learner import CheckedTrials


def fit_scope(world, augmented, reference, program, limit, floor, score, arm):
    horizon = world.interface.horizon
    if followup_program(program):
        tickets, receipt = fit_guard(world, augmented, reference, program, limit, floor, score)
        shared = arm == SCOPE_ARMS[1] and receipt['supported']
        selected = tickets[shared]
        time, roles, _, _ = selected[1]
        receipt.update(selected=selected, shared=shared, permitted_roles=len(roles))
        losses = sum(sample[-1] < floor for sample in receipt['scope'])
        size = len({entry[:2] for entry in time})
        return selected, receipt, losses, size, len(receipt['challenge'])

    proposed = compile_program(reference, program, horizon)
    unscoped = DeadlineController(DecisionGuard(proposed, proposed, horizon, {}, True))
    checked = CheckedTrials(augmented)
    samples = []
    for _ in range(SCOPE_EPISODES):
        trial = episode(checked, limit, unscoped)
        samples.append((observed_changes(trial, reference), score(trial)))
    known = observed_scope(samples, floor, SCOPE_REPEATS)
    scope = tuple((time, action, tuple(sorted(readings))) for (time, action), readings in sorted(known.items()))
    return (program, scope), None, sum(value < floor for _, value in samples), len(known), 0


def audit_proof(trace):
    samples = trace.episodes
    return dict(approved=trace.approved, rejected_unsafe=trace.rejected, audit_episodes=len(samples),
                audit_disagreements=sum(item.disagreement for item in samples), lower_gain=trace.proof['gain_lower'],
                harm_upper=trace.proof['harm_upper'], conditional_harm_upper=trace.proof['exposed_harm_upper'],
                displacement_lower=1. - event_upper(sum(not item.disagreement for item in samples), len(samples), AUDIT_TAIL))


def calibrate(samples, exits):
    positive = [(sample.value, withdrew) for sample, withdrew in zip(samples, exits, strict=True) if sample.candidate]
    withdrew = sum(flag for _, flag in positive)
    return ScopeAudit(len(positive), withdrew, event_upper(withdrew, len(positive), CALIBRATION_TAIL))


def qualify(world, augmented, reference, program, count, seed, floor, score, scope_arm,
            allocation, *, reject_unsafe=False):
    if program is None:
        return None, None, None, None, None, None
    horizon = world.interface.horizon
    limit = world.spent + count * (horizon + 1)
    if (limit > TOTAL or scope_arm not in SCOPE_ARMS
            or count <= SCOPE_EPISODES + ROLE_TRIALS * followup_program(program)):
        raise ValueError('reserve the whole scope fit and audit before testing a repair')
    selected, receipt, losses, scope_size, challenged = fit_scope(
        world, augmented, reference, program, limit, floor, score, scope_arm)
    baseline, candidate = (guarded_policy(reference, ticket, horizon) for ticket in (None, selected))
    exits = []

    def capture(trial):
        exits.append(candidate.base.withdrawal(trial) is not None)
        return score(trial)

    start = world.spent
    maximum = count - SCOPE_EPISODES - challenged
    trace = collect(augmented, baseline, candidate, maximum, limit, seed, floor, AUDIT_TAIL, allocation,
                    capture, reject_unsafe=reject_unsafe)
    if trace is None or len(trace.episodes) != len(exits):
        raise ValueError('the metered qualification omitted an audit outcome')
    proof = dict(scope_episodes=SCOPE_EPISODES, scope_losses=losses, scope=scope_size, **audit_proof(trace))
    log = dict(start=start, episodes=tuple((*astuple(item), withdrew, probability)
                                           for item, withdrew, probability in zip(trace.episodes, exits, trace.probabilities, strict=True)),
               first_gain=trace.first_gain, first_harm=trace.first_harm)
    if not trace.approved:
        return None, None, proof, None, receipt, log
    scope = calibrate(trace.episodes, exits)
    anchor = lower_mean([item.value for item in trace.episodes if item.candidate], MONITOR_TAIL)
    return selected, anchor, proof, scope, receipt, log


def verify_audit(outcome, cap, seed, floor, allocation, *, reject_unsafe=False):
    repair, budget = outcome['repair'], outcome['budget']
    if repair is None:
        return
    archive = repair['audit_log']
    if repair['candidate'] is None:
        if archive is not None or repair['approved']:
            raise ValueError('an absent candidate cannot earn a certificate')
        return
    scope = repair['scope_fit']
    scope_count = SCOPE_EPISODES + (len(scope['challenge']) if scope is not None else 0)
    maximum = budget['audit_episodes'] - scope_count
    start, last = archive['start'], archive['start']
    samples, exits, probabilities = [], [], []
    for record in archive['episodes']:
        sample, withdrew, probability = AuditEpisode(*record[:-2]), record[-2], record[-1]
        if type(withdrew) is not bool or not 1 <= sample.finished - last <= cap:
            raise ValueError('the archive contains an incomplete metered episode')
        samples.append(sample)
        exits.append(withdrew)
        probabilities.append(probability)
        last = sample.finished
    if (last != repair['finish'] or not scope_count <= start - budget['fit_finished'] <= scope_count * cap):
        raise ValueError('the independent audit must follow the protected scope and challenge')
    proof = repair['proof']
    evidence = dict(gain_lower=proof['lower_gain'], harm_upper=proof['harm_upper'], exposed_harm_upper=proof['conditional_harm_upper'])
    trace = AuditTrace(tuple(samples), tuple(probabilities), repair['approved'], proof['rejected_unsafe'],
                       archive['first_gain'], archive['first_harm'], evidence)
    verify(trace, maximum, seed, floor, AUDIT_TAIL, allocation, reject_unsafe=reject_unsafe)
    if any(proof[name] != value for name, value in audit_proof(trace).items()):
        raise ValueError('the audit did not reproduce the release proof')
    if (asdict(calibrate(samples, exits)) if trace.approved else None) != repair['scope_audit']:
        raise ValueError('the monitor calibration did not use the retained audit outcomes')
