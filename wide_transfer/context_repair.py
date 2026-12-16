"""Repair a controller with action comparisons balanced within public histories."""

from dataclasses import asdict, astuple
from random import Random

from online_split_audit import lower_mean
from wide_transfer.allocated_repair_qualification import audit_proof, calibrate
from wide_transfer.compose_decisions_transfer import ARMS as FIT_ARMS, choose
from wide_transfer.composition_backoff_transfer import stress
from wide_transfer.conditional_repair import select as conditional_selection
from wide_transfer.context_balanced_probes import collect as probe, restore
from wide_transfer.decision_guard import EvidenceEpisodes
from wide_transfer.decision_history import ResponsePolicy, history_role
from wide_transfer.envelope_learner import DeadlineController
from wide_transfer.event_timed_repair import ARMS as EVENT_ARMS, compile_program, select as event_selection
from wide_transfer.event_trial_allocation import collect as screen_event
from wide_transfer.exploration_gate_development import permits_exploration
from wide_transfer.feedback_composition import cutoff
from wide_transfer.feedback_role_guard import ARMS as SCOPE_ARMS, ROLE_TRIALS, guarded_policy, qualify as qualify_initial
from wide_transfer.feedback_role_scope import Scope
from wide_transfer.gain_allocation import ARMS as AUDIT_ARMS, collect
from wide_transfer.guarded_transfer import OPERATIONAL, SCOPE_EPISODES
from wide_transfer.history_qualification import fit_guard, guard
from wide_transfer.local_repeat_repair import ARMS as RECOURSE_ARMS, screen_recourse, select as select_recourse
from wide_transfer.monitored_composition_transfer import MONITOR_TAIL, TOTAL, Watch
from wide_transfer.observed_decision_transfer import scout
from wide_transfer.paid_outcome_review import PayoffObserver
from wide_transfer.protected_prefix_repair import AUDIT_TAIL
from wide_transfer.recourse_substitute import ARMS as SUBSTITUTE_ARMS, collect as screen_substitute, select
from wide_transfer.relative_monitor_transfer import checked_return, monitor_pair
from wide_transfer.relevant_challenge import collect as challenge
from wide_transfer.repair_admission import FitDeadline, MINIMUM_RESERVE, RepairWindow
from wide_transfer.repeated_response import RepeatedResponsePolicy
from wide_transfer.scope_shift_monitor import ScopeShift
from wide_transfer.stream_advantage import AdvantageStream
from wide_transfer.transport_learner import CheckedTrials
from wide_transfer.triggered_audit_transfer import CLOCK
from wide_transfer.withdrawal_change_evidence import WithdrawalChangeEvidence


ARMS = ('reset_assigned', 'context_balanced', 'repeat_context')
CONTEXT = 'context_response'


def context_ticket(ticket):
    return ticket is not None and ticket[0] == CONTEXT


def proposal(reference, parent, fitted, horizon, repeat):
    base = compile_program(reference, parent, horizon) if parent is not None else reference
    policy = RepeatedResponsePolicy if repeat else ResponsePolicy
    return DeadlineController(policy(base, horizon, cutoff(parent) if parent else 0, restore(fitted)))


def controller(reference, ticket, horizon):
    if not context_ticket(ticket):
        return guarded_policy(reference, ticket, horizon)
    _, parent, fitted, repeat, permissions, shared = ticket
    candidate = proposal(reference, parent, fitted, horizon, repeat)
    return guard(reference, candidate, horizon, Scope(*(frozenset(keys) for keys in permissions)), shared, history_role)


def qualify(world, augmented, reference, parent, fitted, count, seed, floor, score, repeat):
    if parent is None and not fitted:
        return None, None, None, None, None, None
    horizon = world.interface.horizon
    limit = world.spent + count * (horizon + 1)
    if limit > TOTAL or count <= SCOPE_EPISODES + ROLE_TRIALS:
        raise ValueError('reserve the context scope test and independent audit')
    proposed = proposal(reference, parent, fitted, horizon, repeat)
    candidate, scope_fit = fit_guard(augmented, reference, proposed, horizon, floor, score, history_role)
    audit_start, exits = world.spent, []

    def capture(trial):
        exits.append(candidate.base.withdrawal(trial) is not None)
        return score(trial)

    baseline = guarded_policy(reference, None, horizon)
    audit = collect(augmented, baseline, candidate, count - SCOPE_EPISODES - len(scope_fit['challenge']),
                    limit, seed, floor, AUDIT_TAIL, AUDIT_ARMS[2], capture, reject_unsafe=True)
    if audit is None or len(audit.episodes) != len(exits):
        raise ValueError('the context audit needs a withdrawal outcome for every complete trial')
    proof = dict(scope_episodes=SCOPE_EPISODES,
                 scope_losses=sum(entry[-1] < floor for entry in scope_fit['scope']),
                 scope=len({item[:2] for item in scope_fit['permissions'][0]}), **audit_proof(audit))
    log = dict(start=audit_start, episodes=tuple((*astuple(item), withdrew, probability) for item, withdrew, probability
                                                in zip(audit.episodes, exits, audit.probabilities, strict=True)),
               first_gain=audit.first_gain, first_harm=audit.first_harm)
    if not audit.approved:
        return None, None, proof, None, scope_fit, log
    ticket = (CONTEXT, parent, fitted, repeat, scope_fit['permissions'], scope_fit['shared'])
    anchor = lower_mean([item.value for item in audit.episodes if item.candidate], MONITOR_TAIL)
    return ticket, anchor, proof, calibrate(audit.episodes, exits), scope_fit, log


def attempt(world, augmented, reference, evidence, previous, single, seed, floor, score, arm):
    horizon = world.interface.horizon
    cap, start = horizon + 1, world.spent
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
        budget = dict(start=start, finish=world.spent, status='fit_exhausted', stage=stage,
                      audit_episodes=meter.audit_episodes, fit_deadline=meter.deadline)
        return None, None, None, None, budget
    event_start = meter.spent
    event_evidence = screen_event(meter, reference, scheduled, seed, floor, score)
    parent = event_selection(scheduled, event_evidence, EVENT_ARMS[1], floor)
    history_start = meter.spent
    base = compile_program(reference, parent, horizon) if parent is not None else reference
    fitted, history, evidence = probe(world.environment, base, cutoff(parent) if parent else 0, seed, score,
                                      meter.deadline, stratified=arm != ARMS[0])
    fit_finished = world.spent
    repeat = arm == ARMS[-1]
    active, anchor, proof, scope, scope_fit, audit = qualify(
        world, augmented, reference, parent, fitted, meter.audit_episodes, f'repair:{seed}', floor, score, repeat)
    repair = dict(start=start, finish=world.spent, selection=selection, primary=primary, screen=screen,
                  recourse=recovery, substitution=substitution, assay=screen['global_assay'], scheduled=scheduled,
                  event_start=event_start, event_evidence=event_evidence, parent=parent, history_start=history_start,
                  history=history, history_log=evidence, candidate=(parent, fitted) if parent is not None or fitted else None,
                  proof=proof, approved=active is not None, scope_audit=asdict(scope) if scope is not None else None,
                  scope_fit=scope_fit, audit_log=audit, context=context)
    budget = dict(start=start, finish=world.spent, status='complete', fit_finished=fit_finished,
                  audit_episodes=meter.audit_episodes, fit_deadline=meter.deadline)
    return active, anchor, scope, repair, budget


def run(environment, reference, seed, floor, score, arm):
    if arm not in ARMS:
        raise ValueError('choose a registered context allocation arm')
    if not permits_exploration(environment.interface, floor):
        return dict(refused=True, spent=environment.spent)
    horizon = environment.interface.horizon
    if not 12 <= horizon <= 45:
        raise ValueError('context repair requires a supported public horizon')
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
    policy = controller(reference, active, horizon)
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
        incumbent, active = active, None
        if budget is None:
            previous = incumbent[0][0]
            active, anchor, scope, repair, budget = attempt(
                world, augmented, reference, evidence, previous, single, seed, floor, score, arm)
            if active is not None:
                policy = controller(reference, active, horizon)
                absolute, relative = Watch(anchor), AdvantageStream()
                scope_monitor = WithdrawalChangeEvidence(scope)
                timeline.append((world.spent, active))
    if environment.blocked or world.spent > TOTAL or ledger.incomplete or ledger.active:
        raise ValueError('context repair exceeded the verified protection interface or budget')
    return dict(refused=False, spent=world.spent, paid=any(payment.reward < ledger.floor for payment in ledger.paid),
                timeline=timeline, selected=selected, initial_proof=initial_proof, initial_time=initial_time,
                alarms=alarms, initial_scope=asdict(initial_scope) if initial_scope is not None else None,
                scope_exits=scope_exits, repair=repair, budget=budget, live_times=live_times, live_losses=live_losses,
                raw_losses=raw_losses, protected_losses=protected_losses, monitored_episodes=monitored,
                withdrawal_trials=withdrawal_trials)
