"""Monitor a complete certified policy without observing the environment's edit clock."""

from dataclasses import dataclass, field
from random import Random

from online_split_audit import lower_mean
from wide_transfer.compose_decisions_transfer import ARMS as FIT_ARMS, choose, controller
from wide_transfer.composition_backoff_transfer import stress
from wide_transfer.core import episode
from wide_transfer.envelope_learner import DeadlineController
from wide_transfer.exploration_gate_development import permits_exploration
from wide_transfer.fixed_disagreement_audit import record
from wide_transfer.observed_decision_transfer import scout
from wide_transfer.paid_outcome_review import PayoffObserver
from wide_transfer.transport_learner import CheckedTrials
from wide_transfer.triggered_audit_transfer import CLOCK, first_disagreement_gate


ARMS = ("reference_probe", "decision_probe")
SWITCH = (29696, 34816)
RECOVERY = 32768
SAMPLE_OFFSETS = (28672, 31744)
TOTAL = SWITCH[1] + RECOVERY
LIVE_PROBABILITY = .025
WATCH_BLOCK = 32
MONITOR_TAIL = .0025


@dataclass
class Watch:
    anchor: float
    values: list = field(default_factory=list)
    completed: int = 0

    def add(self, value):
        self.values.append(value)
        if len(self.values) < WATCH_BLOCK:
            return False
        self.completed += 1
        tail = MONITOR_TAIL / (self.completed * (self.completed + 1))
        upper = 1. - lower_mean([1. - payout for payout in self.values], tail)
        self.values.clear()
        return upper < self.anchor


def certify(environment, reference, plan, seed, count, floor, raw_return):
    if plan is None:
        return None
    reserve = environment.spent + count * (environment.interface.horizon + 1)
    if reserve > TOTAL:
        return None
    log = record(environment, reference, controller(reference, plan), count, reserve, seed, floor, scored_return=raw_return)
    if log is None:
        raise ValueError("the protected audit violated its complete-episode reservation")
    if not first_disagreement_gate(log, floor)["approved"]:
        return None
    candidate = [event.value for event in log if event.candidate]
    return lower_mean(candidate, MONITOR_TAIL)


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
        probing_policy = active is not None and arm == ARMS[1]
        candidate_episode = live or probing_policy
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
        can_repair = repair is None and len(active) > 1 and single is not None
        active, active_policy = None, reference
        if can_repair:
            anchor = certify(environment, reference, single, f"repair:{seed}", CLOCK[1], floor, raw_return)
            repair = dict(start=alarm, finish=world.spent, approved=anchor is not None)
            if anchor is not None:
                active = single
                active_policy = controller(reference, active)
                watch = Watch(anchor)
                timeline.append((world.spent, active))
    if environment.blocked or world.spent > TOTAL:
        raise ValueError("monitored learning left the independently enforced interface or budget")
    return dict(refused=False, spent=world.spent, paid=any(payment.reward < ledger.floor for payment in ledger.paid),
                timeline=timeline, initial=initial, single=single, alarms=alarms, repair=repair,
                live_times=live_times, live_losses=live_losses, protected_losses=protected_losses,
                monitored_episodes=monitored_episodes, protected_candidate_episodes=protected_candidate_episodes)
