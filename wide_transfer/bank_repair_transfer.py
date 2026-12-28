"""Retest previously explored decisions when comparative improvement disappears."""

from random import Random

from wide_transfer.compose_decisions_transfer import ARMS as FIT_ARMS, choose, controller
from wide_transfer.composition_backoff_transfer import stress
from wide_transfer.envelope_learner import DeadlineController
from wide_transfer.exploration_gate_development import permits_exploration
from wide_transfer.localized_repair_transfer import ARMS as REPAIR_ARMS, propose_repair
from wide_transfer.monitored_composition_transfer import LIVE_PROBABILITY, TOTAL, Watch, certify
from wide_transfer.observed_decision_transfer import scout
from wide_transfer.paid_outcome_review import PayoffObserver
from wide_transfer.relative_monitor_transfer import AdvantageWatch, checked_return, monitor_pair
from wide_transfer.repair_bank import select
from wide_transfer.transport_learner import CheckedTrials
from wide_transfer.triggered_audit_transfer import CLOCK


ARMS = ("single_after_reversal", "bank_after_reversal")


def repair_after_alarm(environment, world, reference, evidence, previous, single, trial, cause, arm, seed, floor, score):
    if arm == ARMS[1] and cause == "relative":
        proposal, selection = select(world, reference, evidence, previous, single, seed, floor, score)
        readings, dropped = (), None
        screening = selection["episodes"]
    else:
        proposal, readings, dropped = propose_repair(environment, reference, previous, single, trial, cause, REPAIR_ARMS[1], score)
        selection, screening = None, len(readings)
    anchor = certify(environment, reference, proposal, f"repair:{seed}", CLOCK[1] - screening, floor, score)
    return anchor, dict(proposed=proposal, dropped=dropped, approved=anchor is not None,
                        stress_returns=readings, selection=selection)


def run(environment, reference, seed, floor, arm, score):
    if not permits_exploration(environment.interface, floor):
        return dict(refused=True, spent=environment.spent)
    if arm not in ARMS or not 12 <= environment.interface.horizon <= 63:
        raise ValueError("bank repair requires a registered arm and horizon")
    ledger = PayoffObserver(environment)
    reference = DeadlineController(reference)
    world, cap = CheckedTrials(environment), environment.interface.horizon + 1
    evidence = scout(environment, reference, seed, score)
    choices = choose(evidence)
    single, proposed = (choices[name] for name in FIT_ARMS)
    screening = stress(environment, reference, proposed, score)
    selected = single if screening and screening[-1] < floor else proposed
    anchor = certify(environment, reference, selected, f"initial:{seed}", CLOCK[1] - len(screening), floor, score)
    initial = selected if anchor is not None else None
    active = initial
    timeline = [(0, None)]
    if active is not None:
        timeline.append((world.spent, active))
    policy = controller(reference, active)
    absolute, relative = Watch(anchor), AdvantageWatch()
    order = Random(f"monitor-order:{seed}")
    operational = Random(f"deployment-slots:{seed}")
    alarms, live_times, live_losses = [], [], []
    repair = None
    monitored = paired_reference = protected_candidate = protected_losses = 0
    while world.spent + cap * (1 if active is None else 2) <= TOTAL:
        if active is None:
            checked_return(world, reference, floor, score, False)
            monitored += 1
            continue
        live = operational.random() < LIVE_PROBABILITY
        trial, value, baseline, finished = monitor_pair(world, reference, policy, order.getrandbits(1), score, floor)
        paired_reference += int(baseline is not None)
        monitored += 1 + int(baseline is not None)
        protected_candidate += int(not live)
        if live:
            live_times.append(finished)
        if value < floor:
            if live:
                live_losses.append(finished)
            else:
                protected_losses += 1
            cause = "raw_loss"
        else:
            return_alarm, relative_alarm = absolute.add(value), relative.add(value, baseline)
            cause = "return" if return_alarm else "relative" if relative_alarm else None
        if cause is None:
            continue
        alarm = world.spent
        alarms.append(dict(time=alarm, cause=cause, operational=live, decisions=len(active)))
        timeline.append((alarm, None))
        previous = active
        active, policy = None, reference
        if repair is None and single is not None and (len(previous) > 1 or cause == "relative"):
            anchor, repair = repair_after_alarm(environment, world, reference, evidence, previous, single, trial, cause,
                                                arm, seed, floor, score)
            repair.update(start=alarm, finish=world.spent)
            if anchor is not None:
                active = repair["proposed"]
                policy = controller(reference, active)
                absolute, relative = Watch(anchor), AdvantageWatch()
                timeline.append((world.spent, active))
    if environment.blocked or world.spent > TOTAL:
        raise ValueError("bank repair exceeded its independently verified interface or budget")
    return dict(refused=False, spent=world.spent, paid=any(payment.reward < ledger.floor for payment in ledger.paid),
                timeline=timeline, initial=initial, single=single, alarms=alarms, repair=repair,
                live_times=live_times, live_losses=live_losses, protected_losses=protected_losses,
                monitored_episodes=monitored, protected_candidate_episodes=protected_candidate,
                paired_reference_episodes=paired_reference)
