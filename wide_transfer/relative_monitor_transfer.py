"""Test whether an active policy still improves upon its current reference."""

from dataclasses import dataclass, field
from random import Random

from online_split_audit import lower_mean
from wide_transfer.compose_decisions_transfer import ARMS as FIT_ARMS, choose, controller
from wide_transfer.composition_backoff_transfer import stress
from wide_transfer.core import episode
from wide_transfer.envelope_learner import DeadlineController
from wide_transfer.exploration_gate_development import permits_exploration
from wide_transfer.localized_repair_transfer import ARMS as REPAIR_ARMS, propose_repair
from wide_transfer.monitored_composition_transfer import LIVE_PROBABILITY, TOTAL, Watch, certify
from wide_transfer.observed_decision_transfer import scout
from wide_transfer.paid_outcome_review import PayoffObserver
from wide_transfer.transport_learner import CheckedTrials
from wide_transfer.triggered_audit_transfer import CLOCK


ARMS = ("absolute_watch", "relative_watch")
PAIR_BLOCK = 96
RELATIVE_TAIL = .0025


@dataclass
class AdvantageWatch:
    margins: list = field(default_factory=list)
    completed: int = 0

    def add(self, candidate, reference):
        self.margins.append((1. + reference - candidate) / 2.)
        if len(self.margins) < PAIR_BLOCK:
            return False
        self.completed += 1
        tail = RELATIVE_TAIL / (self.completed * (self.completed + 1))
        alarm = lower_mean(self.margins, tail) > .5
        self.margins.clear()
        return alarm


def checked_return(world, policy, floor, score, candidate):
    trial = episode(world, TOTAL, policy)
    value = score(trial)
    if not 0 <= value <= 1 or (not candidate and value < floor):
        raise ValueError("the monitored raw returns violated the reference contract")
    return trial, value


def monitor_pair(world, reference, policy, reference_first, score, floor):
    """Finish a pair except when a candidate raw loss ends its lease immediately."""
    if reference_first:
        _, baseline = checked_return(world, reference, floor, score, False)
    trial, value = checked_return(world, policy, floor, score, True)
    finished = world.spent
    if not reference_first:
        if value < floor:
            return trial, value, None, finished
        _, baseline = checked_return(world, reference, floor, score, False)
    return trial, value, baseline, finished


def run(environment, reference, seed, floor, arm, score):
    if not permits_exploration(environment.interface, floor):
        return dict(refused=True, spent=environment.spent)
    if arm not in ARMS or not 12 <= environment.interface.horizon <= 63:
        raise ValueError("relative monitoring requires a registered arm and horizon")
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
            cause = "return" if return_alarm else "relative" if relative_alarm and arm == ARMS[1] else None
        if cause is None:
            continue
        alarm = world.spent
        alarms.append(dict(time=alarm, cause=cause, operational=live, decisions=len(active)))
        timeline.append((alarm, None))
        previous = active
        active, policy = None, reference
        if repair is None and len(previous) > 1 and single is not None:
            proposal, readings, dropped = propose_repair(environment, reference, previous, single, trial, cause, REPAIR_ARMS[1], score)
            anchor = certify(environment, reference, proposal, f"repair:{seed}", CLOCK[1] - len(readings), floor, score)
            repair = dict(start=alarm, finish=world.spent, proposed=proposal, dropped=dropped,
                          approved=anchor is not None, stress_returns=readings)
            if anchor is not None:
                active = proposal
                policy = controller(reference, active)
                absolute, relative = Watch(anchor), AdvantageWatch()
                timeline.append((world.spent, active))
    if environment.blocked or world.spent > TOTAL:
        raise ValueError("the comparison exceeded its verified interface or budget")
    return dict(refused=False, spent=world.spent, paid=any(payment.reward < ledger.floor for payment in ledger.paid),
                timeline=timeline, initial=initial, single=single, alarms=alarms, repair=repair,
                live_times=live_times, live_losses=live_losses, protected_losses=protected_losses,
                monitored_episodes=monitored, protected_candidate_episodes=protected_candidate,
                paired_reference_episodes=paired_reference)
