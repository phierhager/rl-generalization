"""Meter event repair and challenge the fitted scope before independent certification."""

from dataclasses import asdict

from wide_transfer.conditional_repair import select as conditional_selection
from wide_transfer.feedback_composition import ARMS as FEEDBACK_ARMS, collect as screen_feedback, select as choose_feedback
from wide_transfer.feedback_role_guard import qualify
from wide_transfer.event_timed_repair import ARMS as EVENT_ARMS, select as event_selection
from wide_transfer.local_repeat_repair import ARMS as RECOURSE_ARMS, screen_recourse, select as select_recourse
from wide_transfer.monitored_composition_transfer import TOTAL
from wide_transfer.recourse_substitute import ARMS as SUBSTITUTE_ARMS, collect as screen_substitute, select
from wide_transfer.relevant_challenge import collect
from wide_transfer.repair_admission import FitDeadline, MINIMUM_RESERVE, RepairWindow
from wide_transfer.event_trial_allocation import collect as screen_event
from wide_transfer.triggered_audit_transfer import CLOCK


def attempt(world, augmented, reference, evidence, previous, single, seed, floor, score, arm):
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
    active, anchor, proof, scope, scope_fit = qualify(world, augmented, reference, proposal, meter.audit_episodes,
                                           f'repair:{seed}', floor, score, arm)
    repair = dict(start=start, finish=world.spent, selection=selection, primary=primary, screen=screen,
                  recourse=recovery, substitution=substitution, assay=screen['global_assay'], scheduled=scheduled,
                  event_start=event_start, event_evidence=event_evidence, parent=parent, feedback_start=feedback_start,
                  feedback=feedback, candidate=proposal, proof=proof,
                  approved=active is not None, scope_audit=asdict(scope) if scope is not None else None, scope_fit=scope_fit, context=context)
    budget = dict(start=start, finish=world.spent, status='complete', fit_finished=fit_finished,
                  audit_episodes=meter.audit_episodes, fit_deadline=meter.deadline)
    return active, anchor, scope, repair, budget
