"""Fit the guarded repair on protected evidence and meter its sequential audit."""

from dataclasses import asdict, astuple
from random import Random

from online_split_audit import lower_mean
from wide_transfer.conditional_repair import select as conditional_selection
from wide_transfer.core import episode
from wide_transfer.decision_guard import DecisionGuard, observed_changes, observed_scope
from wide_transfer.envelope_learner import DeadlineController
from wide_transfer.event_timed_repair import ARMS as EVENT_ARMS, select as event_selection
from wide_transfer.event_trial_allocation import collect as screen_event
from wide_transfer.feedback_composition import ARMS as FEEDBACK_ARMS, collect as screen_feedback
from wide_transfer.feedback_composition import compile_program, followup_program, select as choose_feedback
from wide_transfer.feedback_role_guard import ARMS as SCOPE_ARMS, ROLE_TRIALS, fit_guard, guarded_policy
from wide_transfer.fixed_disagreement_audit import AuditEpisode
from wide_transfer.guarded_transfer import SCOPE_EPISODES, SCOPE_REPEATS
from wide_transfer.local_repeat_repair import ARMS as RECOURSE_ARMS, screen_recourse, select as select_recourse
from wide_transfer.monitored_composition_transfer import MONITOR_TAIL, TOTAL
from wide_transfer.protected_prefix_collection import record_until
from wide_transfer.protected_prefix_evidence import audit_prefix, certificate, event_upper
from wide_transfer.recourse_substitute import ARMS as SUBSTITUTE_ARMS, collect as screen_substitute, select
from wide_transfer.relevant_challenge import collect
from wide_transfer.repair_admission import FitDeadline, MINIMUM_RESERVE, RepairWindow
from wide_transfer.scope_shift_monitor import CALIBRATION_TAIL, ScopeAudit
from wide_transfer.transport_learner import CheckedTrials
from wide_transfer.triggered_audit_transfer import ALPHA, ARMS as AUDIT_ARMS, CLOCK, PHASES


AUDIT_TAIL = ALPHA / (len(PHASES) * len(AUDIT_ARMS))


def qualify(world, augmented, reference, program, count, seed, floor, score, scope_arm):
    if program is None:
        return None, None, None, None, None, None
    horizon = world.interface.horizon
    limit = world.spent + count * (horizon + 1)
    followup = followup_program(program)
    if limit > TOTAL or scope_arm not in SCOPE_ARMS or count <= SCOPE_EPISODES + ROLE_TRIALS * followup:
        raise ValueError('reserve the whole repair audit before fitting its guard')
    if followup:
        tickets, receipt = fit_guard(world, augmented, reference, program, limit, floor, score)
        shared = scope_arm == SCOPE_ARMS[1] and receipt['supported']
        selected = tickets[shared]
        times, roles, _, _ = selected[1]
        receipt.update(selected=selected, shared=shared, permitted_roles=len(roles))
        scope_losses = sum(sample[-1] < floor for sample in receipt['scope'])
        scope_size = len({entry[:2] for entry in times})
        challenged = len(receipt['challenge'])
    else:
        proposed = compile_program(reference, program, horizon)
        unscoped = DeadlineController(DecisionGuard(proposed, proposed, horizon, {}, True))
        checked = CheckedTrials(augmented)
        samples = []
        for _ in range(SCOPE_EPISODES):
            trial = episode(checked, limit, unscoped)
            samples.append((observed_changes(trial, reference), score(trial)))
        known = observed_scope(samples, floor, SCOPE_REPEATS)
        selected = program, tuple((time, action, tuple(sorted(readings))) for (time, action), readings in sorted(known.items()))
        receipt, challenged = None, 0
        scope_losses = sum(value < floor for _, value in samples)
        scope_size = len(known)

    baseline = guarded_policy(reference, None, horizon)
    candidate = guarded_policy(reference, selected, horizon)
    exits = []

    def capture(trial):
        exits.append(candidate.base.withdrawal(trial) is not None)
        return score(trial)

    audit_start = world.spent
    audit = record_until(augmented, baseline, candidate, count - SCOPE_EPISODES - challenged,
                         limit, seed, floor, AUDIT_TAIL, capture)
    if audit is None or len(audit) != len(exits):
        raise ValueError('the independently metered audit omitted a protected outcome')
    proof = dict(scope_episodes=SCOPE_EPISODES, scope_losses=scope_losses, scope=scope_size,
                 audit_episodes=len(audit), audit_disagreements=sum(item.disagreement for item in audit),
                 **certificate(audit, floor, AUDIT_TAIL))
    archive = dict(start=audit_start,
                   episodes=tuple((*astuple(item), withdrawn) for item, withdrawn in zip(audit, exits, strict=True)))
    if not proof['approved']:
        return None, None, proof, None, receipt, archive
    positives = [(item.value, withdrawn) for item, withdrawn in zip(audit, exits, strict=True) if item.candidate]
    withdrawals = sum(withdrawn for _, withdrawn in positives)
    upper = event_upper(withdrawals, len(positives), CALIBRATION_TAIL)
    scope = ScopeAudit(len(positives), withdrawals, upper)
    anchor = lower_mean([value for value, _ in positives], MONITOR_TAIL)
    return selected, anchor, proof, scope, receipt, archive


def attempt(world, augmented, reference, evidence, previous, single, seed, floor, score, scope_arm):
    cap = world.interface.horizon + 1
    start = world.spent
    if start + MINIMUM_RESERVE * cap > TOTAL:
        return None, None, None, None, dict(start=start, finish=start, status='admission_refused')
    meter = RepairWindow(world, cap)
    stage = 'selection'
    try:
        primary, selection, context = conditional_selection(meter, reference, evidence, previous, single, seed,
                                                            floor, score, True)
        meter.reserve(CLOCK[1] - selection['episodes'])
        stage = 'challenge'
        screen_start = meter.spent
        screen = collect(meter, reference, primary, evidence, seed, floor, score)
        screen['interactions'] = meter.spent - screen_start
        stage = 'recourse'
        recovery = screen_recourse(meter, reference, screen, floor, score)
        prior = select_recourse(screen, recovery, RECOURSE_ARMS[1], floor)
        stage = 'substitute'
        substitution = screen_substitute(meter, reference, prior, screen['available'], floor, score)
        scheduled = select(prior, substitution, SUBSTITUTE_ARMS[1], floor)
    except FitDeadline:
        return None, None, None, None, dict(start=start, finish=world.spent, status='fit_exhausted', stage=stage,
                                            audit_episodes=meter.audit_episodes, fit_deadline=meter.deadline)

    event_start = meter.spent
    event_evidence = screen_event(meter, reference, scheduled, seed, floor, score)
    parent = event_selection(scheduled, event_evidence, EVENT_ARMS[1], floor)
    feedback_start = meter.spent
    feedback = screen_feedback(meter, reference, parent, seed, floor, score)
    proposal = choose_feedback(parent, feedback, FEEDBACK_ARMS[1], floor)
    fit_finished = world.spent
    active, anchor, proof, scope, scope_fit, audit = qualify(world, augmented, reference, proposal, meter.audit_episodes,
                                                            f'repair:{seed}', floor, score, scope_arm)
    repair = dict(start=start, finish=world.spent, selection=selection, primary=primary, screen=screen,
                  recourse=recovery, substitution=substitution, assay=screen['global_assay'], scheduled=scheduled,
                  event_start=event_start, event_evidence=event_evidence, parent=parent, feedback_start=feedback_start,
                  feedback=feedback, candidate=proposal, proof=proof, approved=active is not None,
                  scope_audit=asdict(scope) if scope is not None else None, scope_fit=scope_fit, audit_log=audit, context=context)
    budget = dict(start=start, finish=world.spent, status='complete', fit_finished=fit_finished,
                  audit_episodes=meter.audit_episodes, fit_deadline=meter.deadline)
    return active, anchor, scope, repair, budget


def verify_audit(outcome, cap, seed, floor):
    """Recompute the stopping decision and monitor calibration from the saved audit."""
    repair, budget = outcome['repair'], outcome['budget']
    if repair is None:
        return
    archive = repair['audit_log']
    if repair['candidate'] is None:
        if archive is not None or repair['approved']:
            raise ValueError('an absent candidate cannot earn a repair certificate')
        return
    scope_fit = repair['scope_fit']
    scope_count = SCOPE_EPISODES + (len(scope_fit['challenge']) if scope_fit is not None else 0)
    start = archive['start']
    log = [AuditEpisode(*row[:-1]) for row in archive['episodes']]
    exits = [row[-1] for row in archive['episodes']]
    maximum = budget['audit_episodes'] - scope_count
    if (not 0 < len(log) <= maximum or log[-1].finished != repair['finish']
            or not scope_count <= start - budget['fit_finished'] <= scope_count * cap):
        raise ValueError('audit evidence must follow the reserved scope fit and challenge')
    assignment = Random(f'repair:{seed}')
    previous = start
    for item, withdrawn in zip(log, exits, strict=True):
        if (item.candidate is not bool(assignment.getrandbits(1)) or type(item.disagreement) is not bool
                or type(withdrawn) is not bool or not floor <= item.paid <= 1.
                or not 1 <= item.finished - previous <= cap):
            raise ValueError('a protected outcome changed the registered coin, payout or episode charge')
        previous = item.finished
    cross = audit_prefix(log, floor, AUDIT_TAIL).joint
    if (cross is None and len(log) != maximum or cross is not None and cross != previous
            or repair['approved'] != (cross is not None)):
        raise ValueError('a decision audit must end at its first certificate or its complete reserve')
    proof = certificate(log, floor, AUDIT_TAIL)
    proof.update(scope_episodes=SCOPE_EPISODES, audit_episodes=len(log),
                 audit_disagreements=sum(item.disagreement for item in log))
    if any(repair['proof'][name] != value for name, value in proof.items()):
        raise ValueError('the recorded independent evidence did not reproduce its proof')
    sample = [withdrawn for item, withdrawn in zip(log, exits, strict=True) if item.candidate]
    count = sum(sample)
    scope = (asdict(ScopeAudit(len(sample), count, event_upper(count, len(sample), CALIBRATION_TAIL)))
             if repair['approved'] else None)
    if repair['scope_audit'] != scope:
        raise ValueError('the recorded withdrawal calibration did not use the stopped audit')
