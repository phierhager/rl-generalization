"""Compare a fitted substitute with reference recourse under common evidence."""

from dataclasses import asdict
from random import Random

from wide_transfer.compose_decisions_transfer import ARMS as FIT_ARMS, choose
from wide_transfer.composition_backoff_transfer import stress
from wide_transfer.conditional_repair import RESERVE, select as conditional_selection
from wide_transfer.decision_guard import EvidenceEpisodes
from wide_transfer.envelope_learner import DeadlineController
from wide_transfer.exploration_gate_development import permits_exploration
from wide_transfer.guarded_transfer import OPERATIONAL
from wide_transfer.recourse_substitute_guard import guarded_policy, qualify
from wide_transfer.local_repeat_repair import ARMS as RECOURSE_ARMS, EXTRA_EPISODES as RECOURSE_EPISODES, screen_recourse, select as select_recourse
from wide_transfer.recourse_substitute import ARMS, EXTRA_EPISODES, collect as screen_substitute, select
from wide_transfer.monitored_composition_transfer import TOTAL, Watch
from wide_transfer.observed_decision_transfer import scout
from wide_transfer.paid_outcome_review import PayoffObserver
from wide_transfer.relative_monitor_transfer import checked_return, monitor_pair
from wide_transfer.repair_challenge_validation import VALIDATION_EPISODES
from wide_transfer.relevant_challenge import EXTRA_EPISODES as CHALLENGE_EPISODES, collect
from wide_transfer.scope_shift_monitor import ScopeShift
from wide_transfer.stream_advantage import AdvantageStream
from wide_transfer.transport_learner import CheckedTrials
from wide_transfer.triggered_audit_transfer import CLOCK


def run(environment, reference, seed, floor, arm, score):
    if not permits_exploration(environment.interface, floor):
        return dict(refused=True, spent=environment.spent)
    horizon = environment.interface.horizon
    if arm not in ARMS or not 12 <= horizon <= 45:
        raise ValueError('a fitted substitute requires a registered arm and horizon')
    ledger = PayoffObserver(environment)
    reference = DeadlineController(reference)
    world, cap = CheckedTrials(environment), horizon + 1
    augmented = EvidenceEpisodes(environment, environment.read_before_action)
    checked_augmented = CheckedTrials(augmented)
    guarded_reference = guarded_policy(reference, None, horizon)
    evidence = scout(environment, reference, seed, score)
    choices = choose(evidence)
    single, proposed = (choices[name] for name in FIT_ARMS)
    screening = stress(environment, reference, proposed, score)
    selected = single if screening and screening[-1] < floor else proposed
    initial_program = None if selected is None else (selected, None)
    active, anchor, initial_proof, initial_scope = qualify(
        world, augmented, reference, initial_program, CLOCK[1] - len(screening), f"initial:{seed}", floor, score)
    initial_time = world.spent
    timeline = [(0, None)]
    if active is not None:
        timeline.append((initial_time, active))
    policy = guarded_policy(reference, active, horizon)
    absolute, relative = Watch(anchor), AdvantageStream()
    scope_monitor = ScopeShift(initial_scope) if initial_scope is not None else None
    order = Random(f"monitor-order:{seed}")
    assignment = Random(f"decision-guard-roles:{seed}")
    alarms, scope_exits, live_times, live_losses, raw_losses = [], [], [], [], []
    withdrawal_trials = []
    repair = None
    protected_losses = monitored = 0
    while world.spent + cap * (1 if active is None else 2) <= TOTAL:
        if active is None:
            checked_return(world, reference, floor, score, False)
            continue
        live = assignment.random() < OPERATIONAL
        trial, value, baseline, finished = monitor_pair(checked_augmented, guarded_reference, policy, order.getrandbits(1), score, floor)
        monitored += 1
        withdrawal = policy.base.withdrawal(trial)
        withdrawn = withdrawal is not None
        if withdrawn:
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
            cause = "raw_loss"
        elif scope_monitor.add(withdrawn):
            cause = "scope"
        else:
            return_alarm, relative_alarm = absolute.add(value), relative.add(value, baseline)
            cause = "return" if return_alarm else "relative" if relative_alarm else None
        if cause is None:
            continue
        alarm = world.spent
        alarms.append(dict(time=alarm, cause=cause, operational=live, trial=monitored))
        timeline.append((alarm, None))
        previous, active = active[0][0], None
        reserve = (CLOCK[1] + CHALLENGE_EPISODES + RECOURSE_EPISODES + EXTRA_EPISODES + VALIDATION_EPISODES + RESERVE) * cap
        if repair is None and world.spent + reserve <= TOTAL:
            primary, selection, context = conditional_selection(world, reference, evidence, previous, single, seed,
                                                               floor, score, True)
            screen_start = world.spent
            screen = collect(world, reference, primary, evidence, seed, floor, score)
            screen['interactions'] = world.spent - screen_start
            recovery = screen_recourse(world, reference, screen, floor, score)
            previous_recourse = select_recourse(screen, recovery, RECOURSE_ARMS[1], floor)
            substitution = screen_substitute(world, reference, previous_recourse, screen['available'], floor, score)
            proposal = select(previous_recourse, substitution, arm, floor)
            active, anchor, proof, repair_scope = qualify(
                world, augmented, reference, proposal, CLOCK[1] - selection['episodes'], f'repair:{seed}', floor, score)
            repair = dict(start=alarm, finish=world.spent, selection=selection, primary=primary,
                          screen=screen, recourse=recovery, substitution=substitution, assay=screen['global_assay'],
                          candidate=proposal, proof=proof, approved=active is not None,
                          scope_audit=asdict(repair_scope) if repair_scope is not None else None, context=context)
            if active is not None:
                policy = guarded_policy(reference, active, horizon)
                absolute, relative = Watch(anchor), AdvantageStream()
                scope_monitor = ScopeShift(repair_scope)
                timeline.append((world.spent, active))
    if environment.blocked or world.spent > TOTAL or ledger.incomplete or ledger.active:
        raise ValueError("the local repair exceeded its verified interface or interaction reserve")
    return dict(refused=False, spent=world.spent, paid=any(payment.reward < ledger.floor for payment in ledger.paid),
                timeline=timeline, selected=selected, initial_proof=initial_proof, initial_time=initial_time, alarms=alarms,
                initial_scope=asdict(initial_scope) if initial_scope is not None else None,
                scope_exits=scope_exits, repair=repair, live_times=live_times, live_losses=live_losses,
                raw_losses=raw_losses, protected_losses=protected_losses, monitored_episodes=monitored,
                withdrawal_trials=withdrawal_trials)
