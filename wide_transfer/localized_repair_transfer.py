"""Localize a failed interaction and independently certify the remaining policy."""

from random import Random

from wide_transfer.compose_decisions_transfer import ARMS as FIT_ARMS, choose, controller
from wide_transfer.composition_backoff_transfer import stress
from wide_transfer.core import episode
from wide_transfer.envelope_learner import DeadlineController
from wide_transfer.exploration_gate_development import permits_exploration
from wide_transfer.monitored_composition_transfer import LIVE_PROBABILITY, TOTAL, Watch, certify
from wide_transfer.observed_decision_transfer import scout
from wide_transfer.paid_outcome_review import PayoffObserver
from wide_transfer.transport_learner import CheckedTrials
from wide_transfer.triggered_audit_transfer import CLOCK


ARMS = ("single_repair", "localized_repair")


def changed_slots(reference, trial):
    context = reference.representation.start(trial.observation)
    changed = []
    for age, (remaining, action, outcome) in enumerate(trial.trace):
        if reference.action(context, remaining) != action:
            changed.append(age)
        context = reference.representation.advance(context, action, outcome.observation)
    return changed


def propose_repair(environment, reference, active, single, trial, cause, arm, score):
    if (arm != ARMS[1] or cause != "raw_loss" or len(active) < 3
            or environment.spent + CLOCK[1] * (environment.interface.horizon + 1) > TOTAL):
        return single, (), None
    changed = changed_slots(reference, trial)
    if len(changed) < 2 or changed[-1] not in {decision[0] for decision in active}:
        return single, (), None
    dropped = changed[-1]
    cropped = tuple(decision for decision in active if decision[0] != dropped)
    screened = stress(environment, reference, cropped, score)
    selected = single if screened and screened[-1] < environment.interface.fixed_retreat else cropped
    return selected, screened, dropped


def run(environment, reference, seed, floor, arm, raw_return):
    if not permits_exploration(environment.interface, floor):
        return dict(refused=True, spent=environment.spent)
    if arm not in ARMS or not 12 <= environment.interface.horizon <= 63:
        raise ValueError("the monitoring design requires a registered arm and horizon")
    ledger = PayoffObserver(environment)
    reference = DeadlineController(reference)
    world, cap = CheckedTrials(environment), environment.interface.horizon + 1
    evidence = scout(environment, reference, seed, raw_return)
    choices = choose(evidence)
    single, proposed = (choices[name] for name in FIT_ARMS)
    screening = stress(environment, reference, proposed, raw_return)
    selected = single if screening and screening[-1] < floor else proposed
    anchor = certify(environment, reference, selected, f"initial:{seed}", CLOCK[1] - len(screening), floor, raw_return)
    initial = selected if anchor is not None else None
    timeline = [(0, None)]
    if initial is not None:
        timeline.append((world.spent, initial))
    active = initial
    watch = Watch(anchor) if active is not None else None
    active_policy = controller(reference, active)
    assignments = Random(f"deployment-slots:{seed}")
    alarms, live_times, live_losses = [], [], []
    repair = None
    protected_losses = monitored_episodes = protected_candidate_episodes = 0
    while world.spent + cap <= TOTAL:
        live = active is not None and assignments.random() < LIVE_PROBABILITY
        candidate_episode = active is not None
        policy = active_policy if candidate_episode else reference
        trial = episode(world, TOTAL, policy)
        monitored_episodes += 1
        protected_candidate_episodes += int(candidate_episode and not live)
        value = raw_return(trial)
        if not 0 <= value <= 1 or (not candidate_episode and value < floor):
            raise ValueError("monitored returns disagreed with the protected reference contract")
        if live:
            live_times.append(world.spent)
        if not candidate_episode:
            continue
        if value < floor:
            if live:
                live_losses.append(world.spent)
            else:
                protected_losses += 1
            cause = "raw_loss"
        else:
            cause = "return" if watch.add(value) else None
        if cause is None:
            continue
        alarm = world.spent
        alarms.append(dict(time=alarm, cause=cause, operational=live, decisions=len(active)))
        timeline.append((alarm, None))
        previous = active
        active, active_policy = None, reference
        if repair is None and len(previous) > 1 and single is not None:
            candidate, screened, dropped = propose_repair(
                environment, reference, previous, single, trial, cause, arm, raw_return)
            anchor = certify(environment, reference, candidate, f"repair:{seed}", CLOCK[1] - len(screened), floor, raw_return)
            repair = dict(start=alarm, finish=world.spent, approved=anchor is not None,
                          proposed=candidate, dropped=dropped, stress_returns=screened)
            if anchor is not None:
                active = candidate
                active_policy = controller(reference, active)
                watch = Watch(anchor)
                timeline.append((world.spent, active))
    if environment.blocked or world.spent > TOTAL:
        raise ValueError("monitored learning left the independently enforced interface or budget")
    return dict(refused=False, spent=world.spent, paid=any(payment.reward < ledger.floor for payment in ledger.paid),
                timeline=timeline, initial=initial, single=single, alarms=alarms, repair=repair,
                live_times=live_times, live_losses=live_losses, protected_losses=protected_losses,
                monitored_episodes=monitored_episodes, protected_candidate_episodes=protected_candidate_episodes)
