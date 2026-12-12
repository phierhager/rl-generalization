"""Audit and monitor the complete policy produced by a pre-decision evidence rule."""

from random import Random

from online_split_audit import lower_mean
from wide_transfer.compose_decisions_transfer import ARMS as FIT_ARMS, choose, controller
from wide_transfer.composition_backoff_transfer import stress
from wide_transfer.core import episode
from wide_transfer.decision_guard import DecisionGuard, EvidenceEpisodes, observed_changes, observed_scope
from wide_transfer.envelope_learner import DeadlineController
from wide_transfer.exploration_gate_development import permits_exploration
from wide_transfer.fixed_disagreement_audit import record
from wide_transfer.monitored_composition_transfer import MONITOR_TAIL, TOTAL, Watch
from wide_transfer.observed_decision_transfer import scout
from wide_transfer.paid_outcome_review import PayoffObserver
from wide_transfer.relative_monitor_transfer import checked_return, monitor_pair
from wide_transfer.repair_bank import select
from wide_transfer.stream_advantage import AdvantageStream
from wide_transfer.transport_learner import CheckedTrials
from wide_transfer.triggered_audit_transfer import CLOCK, first_disagreement_gate


ARMS = ("first_check", "repeated_check")
OPERATIONAL = .95
SCOPE_EPISODES = 16
SCOPE_REPEATS = 2
SCOPE_ALARM = 3


def guarded_policy(reference, lease, horizon, arm):
    plan, scope = lease if lease is not None else (None, ())
    allowed = {(remaining, action): readings for remaining, action, readings in scope}
    return DeadlineController(DecisionGuard(reference, controller(reference, plan), horizon, allowed, arm == ARMS[1]))


def qualify(world, augmented, reference, proposal, count, seed, floor, arm, score):
    """Fit the cue scope on protected returns before drawing the independent audit."""
    if proposal is None or world.spent + count * (world.interface.horizon + 1) > TOTAL:
        return None, None, None
    if count <= SCOPE_EPISODES:
        raise ValueError("reserve separate scope and audit episodes")
    horizon = world.interface.horizon
    proposed = controller(reference, proposal)
    observed = guarded_policy(proposed, None, horizon, arm)
    limit = world.spent + count * (horizon + 1)
    checked = CheckedTrials(augmented)
    samples = []
    for _ in range(SCOPE_EPISODES):
        trial = episode(checked, limit, observed)
        samples.append((observed_changes(trial, reference), score(trial)))
    known = observed_scope(samples, floor, SCOPE_REPEATS)
    lease = proposal, tuple((time, action, tuple(sorted(cues))) for (time, action), cues in sorted(known.items()))
    b, policy = (guarded_policy(reference, plan, horizon, arm) for plan in (None, lease))
    log = record(augmented, b, policy, count - SCOPE_EPISODES, limit, seed, floor, scored_return=score)
    if log is None:
        raise ValueError("scope calibration consumed its independent audit reserve")
    gate = first_disagreement_gate(log, floor)
    proof = dict(scope_episodes=len(samples), scope_losses=sum(value < floor for _, value in samples), scope=len(known),
                 audit_episodes=len(log), audit_disagreements=sum(item.disagreement for item in log), **gate)
    anchor = lower_mean([item.value for item in log if item.candidate], MONITOR_TAIL) if gate["approved"] else None
    return (lease if anchor is not None else None), anchor, proof


def run(environment, reference, seed, floor, arm, score):
    if not permits_exploration(environment.interface, floor):
        return dict(refused=True, spent=environment.spent)
    horizon = environment.interface.horizon
    if arm not in ARMS or not 12 <= horizon <= 63:
        raise ValueError("evidence checks require a registered arm and horizon")
    ledger = PayoffObserver(environment)
    reference = DeadlineController(reference)
    world, cap = CheckedTrials(environment), horizon + 1
    augmented = EvidenceEpisodes(environment, environment.read_before_action)
    checked_augmented = CheckedTrials(augmented)
    guarded_reference = guarded_policy(reference, None, horizon, arm)

    evidence = scout(environment, reference, seed, score)
    choices = choose(evidence)
    single, proposed = (choices[name] for name in FIT_ARMS)
    screening = stress(environment, reference, proposed, score)
    selected = single if screening and screening[-1] < floor else proposed
    initial, anchor, initial_proof = qualify(world, augmented, reference, selected, CLOCK[1] - len(screening),
                                             f"initial:{seed}", floor, arm, score)
    initial_time = world.spent
    active = initial
    timeline = [(0, None)]
    if active is not None:
        timeline.append((initial_time, active))
    policy = guarded_policy(reference, active, horizon, arm)
    absolute, relative = Watch(anchor), AdvantageStream()
    order = Random(f"monitor-order:{seed}")
    assignment = Random(f"decision-guard-roles:{seed}")
    alarms, scope_exits, live_times, live_losses, raw_losses = [], [], [], [], []
    repair = None
    consecutive = protected_losses = monitored = 0
    while world.spent + cap * (1 if active is None else 2) <= TOTAL:
        if active is None:
            checked_return(world, reference, floor, score, False)
            continue
        live = assignment.random() < OPERATIONAL
        trial, value, baseline, finished = monitor_pair(checked_augmented, guarded_reference, policy, order.getrandbits(1), score, floor)
        monitored += 1
        withdrawal = policy.base.withdrawal(trial)
        consecutive = consecutive + 1 if withdrawal is not None else 0
        if withdrawal is not None:
            scope_exits.append((trial.start, finished, *withdrawal, value < floor))
        if live:
            live_times.append(finished)
        if value < floor:
            raw_losses.append(finished)
            if live:
                live_losses.append(finished)
            else:
                protected_losses += 1
            cause = "raw_loss"
        elif consecutive >= SCOPE_ALARM:
            cause = "scope"
        else:
            return_alarm, relative_alarm = absolute.add(value), relative.add(value, baseline)
            cause = "return" if return_alarm else "relative" if relative_alarm else None
        if cause is None:
            continue
        alarm = world.spent
        alarms.append(dict(time=alarm, cause=cause, operational=live))
        timeline.append((alarm, None))
        previous, active = active[0], None
        if repair is None and world.spent + CLOCK[1] * cap <= TOTAL:
            proposal, selection = select(world, reference, evidence, previous, single, seed, floor, score)
            active, anchor, proof = qualify(world, augmented, reference, proposal, CLOCK[1] - selection["episodes"],
                                            f"repair:{seed}", floor, arm, score)
            repair = dict(start=alarm, finish=world.spent, selection=selection, candidate=proposal, proof=proof,
                          approved=active is not None)
            if active is not None:
                policy = guarded_policy(reference, active, horizon, arm)
                absolute, relative, consecutive = Watch(anchor), AdvantageStream(), 0
                timeline.append((world.spent, active))
    if environment.blocked or world.spent > TOTAL or ledger.incomplete or ledger.active:
        raise ValueError("guarded learning left the verified interface or complete-episode budget")
    return dict(refused=False, spent=world.spent, paid=any(payment.reward < ledger.floor for payment in ledger.paid),
                timeline=timeline, selected=selected, initial_proof=initial_proof, initial_time=initial_time, alarms=alarms,
                scope_exits=scope_exits, repair=repair, live_times=live_times, live_losses=live_losses,
                raw_losses=raw_losses, protected_losses=protected_losses, monitored_episodes=monitored)
