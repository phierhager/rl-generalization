"""Retain metered repairs that pass an absolute lease check."""

from dataclasses import asdict
from random import Random

from wide_transfer import repeat_assurance_repair as prior
from wide_transfer.lease_retention_gate import controller, retain, retained


ARMS = (prior.ARMS[-1], 'metered_lease_retention')


def repair_after_alarm(world, augmented, reference, evidence, previous, single, seed, floor, score):
    horizon = world.interface.horizon
    cap, start = horizon + 1, world.spent
    if start + prior.MINIMUM_RESERVE * cap > prior.TOTAL:
        return None, None, None, None, dict(start=start, finish=start, status='admission_refused'), None, None
    meter = prior.RepairWindow(world, cap)
    stage = 'selection'
    try:
        primary, selection, context = prior.conditional_selection(meter, reference, evidence, previous, single, seed,
                                                                  floor, score, True)
        meter.reserve(prior.CLOCK[1] - selection['episodes'])
        stage = 'challenge'
        screen_start = meter.spent
        screen = prior.challenge(meter, reference, primary, evidence, seed, floor, score)
        screen['interactions'] = meter.spent - screen_start
        stage = 'recourse'
        recovery = prior.screen_recourse(meter, reference, screen, floor, score)
        preceding = prior.select_recourse(screen, recovery, prior.RECOURSE_ARMS[1], floor)
        stage = 'substitute'
        substitution = prior.screen_substitute(meter, reference, preceding, screen['available'], floor, score)
        scheduled = prior.select(preceding, substitution, prior.SUBSTITUTE_ARMS[1], floor)
    except prior.FitDeadline:
        budget = dict(start=start, finish=world.spent, status='fit_exhausted', stage=stage,
                      audit_episodes=meter.audit_episodes, fit_deadline=meter.deadline)
        return None, None, None, None, budget, None, None

    event_start = meter.spent
    event_evidence = prior.screen_event(meter, reference, scheduled, seed, floor, score)
    parent = prior.event_selection(scheduled, event_evidence, prior.EVENT_ARMS[1], floor)
    history_start = world.spent
    base = prior.compile_program(reference, parent, horizon) if parent is not None else reference
    fitted, history, history_log = prior.probe(world.environment, base, prior.cutoff(parent) if parent else 0,
                                               seed, score, meter.deadline, stratified=True)
    fit_finished = world.spent
    review = retention = None
    if fitted:
        proposal = prior.proposal(reference, parent, fitted, horizon, True)
        _, preliminary = prior.fit_guard(augmented, reference, proposal, horizon, floor, score, prior.history_role)
        tentative = prior.CONTEXT, parent, fitted, True, preliminary['permissions'], preliminary['shared']
        active, anchor, scope, retention = retain(augmented, reference, tentative, f'review:{seed}', floor, score)
        retention['preliminary_scope'] = preliminary
        scope_fit = audit = proof = None
        if active is None and retention['status'] != 'mode_mismatch':
            active, anchor, scope, review = prior.review_repeat(
                world, augmented, reference, tentative, seed, floor, score, prior.ARMS[-1])
            review['preliminary_scope'] = preliminary
            proof, scope_fit, audit = (review[name] for name in ('proof', 'scope_fit', 'audit_log'))
    else:
        active, anchor, proof, scope, scope_fit, audit = prior.qualify(
            world, augmented, reference, parent, fitted, meter.audit_episodes, f'repair:{seed}', floor, score, True)

    repair = dict(start=start, finish=world.spent, selection=selection, primary=primary, screen=screen,
                  recourse=recovery, substitution=substitution, assay=screen['global_assay'], scheduled=scheduled,
                  event_start=event_start, event_evidence=event_evidence, parent=parent, history_start=history_start,
                  history=history, history_log=history_log, candidate=(parent, fitted) if parent is not None or fitted else None,
                  proof=proof, approved=active is not None, scope_audit=asdict(scope) if scope is not None else None,
                  scope_fit=scope_fit, audit_log=audit, context=context)
    budget = dict(start=start, finish=world.spent, status='complete', fit_finished=fit_finished,
                  audit_episodes=meter.audit_episodes, fit_deadline=meter.deadline)
    return active, anchor, scope, repair, budget, review, retention


def run(environment, base, seed, floor, score, arm):
    if arm == ARMS[0]:
        result = prior.run(environment, base, seed, floor, score, arm)
        return result if result['refused'] else dict(result, retention=None, lease_retired=None, retention_times=[])
    if arm != ARMS[1]:
        raise ValueError('choose a registered metered-retention arm')
    if not prior.permits_exploration(environment.interface, floor):
        return dict(refused=True, spent=environment.spent)
    horizon = environment.interface.horizon
    if not 12 <= horizon <= 45:
        raise ValueError('context repair requires a supported public horizon')

    ledger = prior.PayoffObserver(environment)
    reference = prior.DeadlineController(base)
    world, cap = prior.CheckedTrials(environment), horizon + 1
    augmented = prior.EvidenceEpisodes(environment, environment.read_before_action)
    checked = prior.CheckedTrials(augmented)
    guarded_reference = prior.guarded_policy(reference, None, horizon)
    evidence = prior.scout(environment, reference, seed, score)
    choices = prior.choose(evidence)
    single, proposed = (choices[name] for name in prior.FIT_ARMS)
    screening = prior.stress(environment, reference, proposed, score)
    selected = single if screening and screening[-1] < floor else proposed
    program = (selected, None) if selected is not None else None
    active, anchor, initial_proof, initial_scope, _ = prior.qualify_initial(
        world, augmented, reference, program, prior.CLOCK[1] - len(screening), f'initial:{seed}', floor, score, prior.SCOPE_ARMS[1])
    initial_time = world.spent
    timeline = [(0, None)]
    if active is not None:
        timeline.append((initial_time, active))
    policy = controller(reference, active, horizon)
    absolute, relative = prior.Watch(anchor), prior.AdvantageStream()
    scope_monitor = prior.ScopeShift(initial_scope) if initial_scope is not None else None
    order = Random(f'monitor-order:{seed}')
    assignment = Random(f'decision-guard-roles:{seed}')
    alarms, scope_exits, live_times, live_losses, raw_losses, withdrawal_trials = [], [], [], [], [], []
    retention_times = []
    repair = budget = review = retention = lease_retired = requests_left = None
    protected_losses = monitored = 0
    while world.spent + cap * (1 if active is None else 2) <= prior.TOTAL:
        if retained(active):
            capability = environment.pressure_capability()
            intact = capability is not None and asdict(capability) == retention['capability']
            if requests_left == 0 or not intact:
                lease_retired = dict(time=world.spent, cause='expiry' if intact else 'contract')
                timeline.append((world.spent, None))
                active = None
        if active is None:
            prior.checked_return(world, reference, floor, score, False)
            continue
        live = assignment.random() < prior.OPERATIONAL
        trial, value, baseline, finished = prior.monitor_pair(checked, guarded_reference, policy, order.getrandbits(1), score, floor)
        monitored += 1
        if retained(active):
            requests_left -= 1
            retention_times.append((finished, world.spent))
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
            if retained(active) and requests_left == 0:
                lease_retired = dict(time=world.spent, cause='expiry')
                timeline.append((world.spent, None))
                active = None
            continue
        alarm = world.spent
        alarms.append(dict(time=alarm, cause=cause, operational=live, trial=monitored))
        timeline.append((alarm, None))
        incumbent, active = active, None
        if budget is None:
            previous = incumbent[0][0]
            active, anchor, scope, repair, budget, review, retention = repair_after_alarm(
                world, augmented, reference, evidence, previous, single, seed, floor, score)
            if active is not None:
                requests_left = active[-1] if retained(active) else None
                policy = controller(reference, active, horizon)
                absolute, relative = prior.Watch(anchor), prior.AdvantageStream()
                scope_monitor = prior.WithdrawalChangeEvidence(scope)
                timeline.append((world.spent, active))
    if environment.blocked or world.spent > prior.TOTAL or ledger.incomplete or ledger.active:
        raise ValueError('context repair exceeded the verified protection interface or budget')
    return dict(refused=False, spent=world.spent, paid=any(payment.reward < ledger.floor for payment in ledger.paid),
                timeline=timeline, selected=selected, initial_proof=initial_proof, initial_time=initial_time,
                alarms=alarms, initial_scope=asdict(initial_scope) if initial_scope is not None else None,
                scope_exits=scope_exits, repair=repair, budget=budget, live_times=live_times, live_losses=live_losses,
                raw_losses=raw_losses, protected_losses=protected_losses, monitored_episodes=monitored,
                withdrawal_trials=withdrawal_trials, review=review, retention=retention,
                lease_retired=lease_retired, retention_times=retention_times)
