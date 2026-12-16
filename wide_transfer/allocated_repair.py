"""Run protected online recovery with metered feedback fitting and adaptive audit."""

from dataclasses import asdict
from random import Random

from wide_transfer import budgeted_feedback_discovery, feedback_composition, feedback_screen_reranking
from wide_transfer.allocated_repair_qualification import qualify
from wide_transfer.compose_decisions_transfer import ARMS as FIT_ARMS, choose
from wide_transfer.composition_backoff_transfer import stress
from wide_transfer.conditional_repair import select as conditional_selection
from wide_transfer.decision_guard import EvidenceEpisodes
from wide_transfer.envelope_learner import DeadlineController
from wide_transfer.event_timed_repair import ARMS as EVENT_ARMS, select as event_selection
from wide_transfer.event_trial_allocation import collect as screen_event
from wide_transfer.exploration_gate_development import permits_exploration
from wide_transfer.feedback_role_guard import ARMS as SCOPE_ARMS, guarded_policy, qualify as qualify_initial
from wide_transfer.gain_allocation import ARMS as AUDIT_ARMS
from wide_transfer.guarded_transfer import OPERATIONAL
from wide_transfer.local_repeat_repair import ARMS as RECOURSE_ARMS, screen_recourse, select as select_recourse
from wide_transfer.monitored_composition_transfer import TOTAL, Watch
from wide_transfer.observed_decision_transfer import scout
from wide_transfer.paid_outcome_review import PayoffObserver
from wide_transfer.recourse_substitute import ARMS as SUBSTITUTE_ARMS, collect as screen_substitute, select
from wide_transfer.relative_monitor_transfer import checked_return, monitor_pair
from wide_transfer.relevant_challenge import collect as challenge
from wide_transfer.repair_admission import FitDeadline, MINIMUM_RESERVE, RepairWindow
from wide_transfer.scope_shift_monitor import ScopeShift
from wide_transfer.stream_advantage import AdvantageStream
from wide_transfer.transport_learner import CheckedTrials
from wide_transfer.triggered_audit_transfer import CLOCK
from wide_transfer.withdrawal_change_evidence import WithdrawalChangeEvidence


ARMS = ('balanced', 'adaptive_audit', 'adaptive_audit_and_wider_screen')
MONITORS = {'calibrated': ScopeShift, 'common_rate': WithdrawalChangeEvidence}


def fit_feedback(window, reference, parent, seed, floor, score, wider):
    if not wider:
        collect = feedback_composition.collect
    elif window.spent + feedback_composition.RESERVE * window.cap <= window.deadline:
        collect = feedback_screen_reranking.collect
    else:
        collect = budgeted_feedback_discovery.collect
    return collect(window, reference, parent, seed, floor, score)


def attempt(world, augmented, reference, evidence, previous, single, seed, floor, score, arm):
    cap, start = world.interface.horizon + 1, world.spent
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
        screen = challenge(meter, reference, primary, evidence, seed, floor, score)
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
    feedback = fit_feedback(meter, reference, parent, seed, floor, score, arm == ARMS[2])
    proposal = feedback_composition.select(parent, feedback, feedback_composition.ARMS[1], floor)
    fit_finished = world.spent
    balanced = arm == ARMS[0]
    active, anchor, proof, scope, scope_fit, audit = qualify(
        world, augmented, reference, proposal, meter.audit_episodes, f'repair:{seed}', floor, score, SCOPE_ARMS[1],
        AUDIT_ARMS[0] if balanced else AUDIT_ARMS[2], reject_unsafe=not balanced)
    repair = dict(start=start, finish=world.spent, selection=selection, primary=primary, screen=screen,
                  recourse=recovery, substitution=substitution, assay=screen['global_assay'], scheduled=scheduled,
                  event_start=event_start, event_evidence=event_evidence, parent=parent, feedback_start=feedback_start,
                  feedback=feedback, candidate=proposal, proof=proof, approved=active is not None,
                  scope_audit=asdict(scope) if scope is not None else None, scope_fit=scope_fit, audit_log=audit, context=context)
    budget = dict(start=start, finish=world.spent, status='complete', fit_finished=fit_finished,
                  audit_episodes=meter.audit_episodes, fit_deadline=meter.deadline)
    return active, anchor, scope, repair, budget


def run(environment, reference, seed, floor, score, arm, monitor):
    if arm not in ARMS or monitor not in MONITORS:
        raise ValueError('choose a known certification arm and withdrawal monitor')
    if not permits_exploration(environment.interface, floor):
        return dict(refused=True, spent=environment.spent)
    horizon = environment.interface.horizon
    if not 12 <= horizon <= 45:
        raise ValueError('the metered feedback learner requires a supported horizon')
    ledger = PayoffObserver(environment)
    reference = DeadlineController(reference)
    world, cap = CheckedTrials(environment), horizon + 1
    augmented = EvidenceEpisodes(environment, environment.read_before_action)
    checked = CheckedTrials(augmented)
    guarded_reference = guarded_policy(reference, None, horizon)
    evidence = scout(environment, reference, seed, score)
    choices = choose(evidence)
    single, proposed = (choices[name] for name in FIT_ARMS)
    screening = stress(environment, reference, proposed, score)
    selected = single if screening and screening[-1] < floor else proposed
    program = (selected, None) if selected is not None else None
    active, anchor, initial_proof, initial_scope, _ = qualify_initial(
        world, augmented, reference, program, CLOCK[1] - len(screening), f'initial:{seed}', floor, score, SCOPE_ARMS[1])
    initial_time = world.spent
    timeline = [(0, None)]
    if active is not None:
        timeline.append((initial_time, active))
    policy = guarded_policy(reference, active, horizon)
    absolute, relative = Watch(anchor), AdvantageStream()
    scope_monitor = ScopeShift(initial_scope) if initial_scope is not None else None
    order = Random(f'monitor-order:{seed}')
    assignment = Random(f'decision-guard-roles:{seed}')
    alarms, scope_exits, live_times, live_losses, raw_losses, withdrawal_trials = [], [], [], [], [], []
    repair = budget = None
    protected_losses = monitored = 0
    while world.spent + cap * (1 if active is None else 2) <= TOTAL:
        if active is None:
            checked_return(world, reference, floor, score, False)
            continue
        live = assignment.random() < OPERATIONAL
        trial, value, baseline, finished = monitor_pair(checked, guarded_reference, policy, order.getrandbits(1), score, floor)
        monitored += 1
        withdrawal = policy.base.withdrawal(trial)
        if withdrawal is not None:
            scope_exits.append((trial.start, finished, *withdrawal, value < floor))
            withdrawal_trials.append(monitored)
        if live:
            live_times.append(finished)
        if value < floor:
            raw_losses.append(finished)
            if live:
                live_losses.append(finished)
            else:
                protected_losses += 1
            cause = 'raw_loss'
        elif scope_monitor.add(withdrawal is not None):
            cause = 'scope'
        else:
            return_alarm, relative_alarm = absolute.add(value), relative.add(value, baseline)
            cause = 'return' if return_alarm else 'relative' if relative_alarm else None
        if cause is None:
            continue
        alarm = world.spent
        alarms.append(dict(time=alarm, cause=cause, operational=live, trial=monitored))
        timeline.append((alarm, None))
        previous, active = active[0][0], None
        if budget is None:
            active, anchor, scope, repair, budget = attempt(
                world, augmented, reference, evidence, previous, single, seed, floor, score, arm)
            if active is not None:
                policy = guarded_policy(reference, active, horizon)
                absolute, relative = Watch(anchor), AdvantageStream()
                scope_monitor = MONITORS[monitor](scope)
                timeline.append((world.spent, active))
    if environment.blocked or world.spent > TOTAL or ledger.incomplete or ledger.active:
        raise ValueError('the feedback repair exceeded the verified interface or budget')
    return dict(refused=False, spent=world.spent, paid=any(payment.reward < ledger.floor for payment in ledger.paid),
                timeline=timeline, selected=selected, initial_proof=initial_proof, initial_time=initial_time, alarms=alarms,
                initial_scope=asdict(initial_scope) if initial_scope is not None else None,
                scope_exits=scope_exits, repair=repair, budget=budget, live_times=live_times, live_losses=live_losses,
                raw_losses=raw_losses, protected_losses=protected_losses, monitored_episodes=monitored,
                withdrawal_trials=withdrawal_trials)
