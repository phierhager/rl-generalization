"""Withdraw changed feedback and first try a repair in its validated public view."""

from online_study.learning import Controller, Representation
from wide_transfer import adaptive_structure_learner as structure
from wide_transfer import public_response_learner as response
from wide_transfer import temporal_portfolio_learner as temporal
from wide_transfer.continual_evaluation import TOTAL
from wide_transfer.core import episode
from wide_transfer.evidence_budget import BUDGET
from wide_transfer.exploration_gate_development import permits_exploration
from wide_transfer.guarded_completion import GuardedCompletion
from wide_transfer.guarded_counter import GuardedCounter
from wide_transfer.guarded_writes import GuardedWrites
from wide_transfer.live_response_learner import ARMS, ATTEMPT_OFFSET, deploy, save
from wide_transfer.protected_monitor_development import CALIBRATION_BATCHES, TRAIN_BATCHES, actions_to_probe
from wide_transfer.public_readout_development import expose_public
from wide_transfer.public_response_policy import RecordedResponse
from wide_transfer.response_live_development import CALIBRATION, ObservedTrials, ResponseAlarm
from wide_transfer.response_transport_live_development import repair
from wide_transfer.sequential_ranks import SequentialRanks
from wide_transfer.transport_learner import EnvelopeBreach, empty_proof


class InitialRanks:
    """Calibrate on the first protected deployments of this fixed policy."""

    def __init__(self, seed):
        self.seed, self.rank, self.scores = seed, None, []

    def observe(self, value):
        if self.rank is None:
            self.scores.append(value)
            if len(self.scores) == CALIBRATION:
                self.rank = SequentialRanks(self.seed, self.scores)
            return 0.
        return self.rank.observe(value)


class ResponseWatch(ResponseAlarm):
    def __init__(self, feedback, seed):
        self.feedback, self.time, self.ready = feedback, None, None
        self.ranks = InitialRanks(f"transport-response:{seed}")

    def step(self, action, result, time):
        super().step(action, result, time)
        if self.ready is None and self.ranks.rank is not None:
            self.ready = time


class Monitors:
    def __init__(self, pulses, watch):
        self.pulses, self.watch = pulses, watch
        self.cap = pulses.cap if pulses is not None else 0

    def alarm(self, world):
        if self.watch.alarm(world):
            return True
        if self.pulses is None:
            return False
        world.watch = None
        try:
            return self.pulses.alarm(world)
        finally:
            world.watch = self.watch


def run(environment, seed, floor, arm=ARMS[1]):
    interface = environment.interface
    actions = actions_to_probe(interface)
    training_end = BUDGET.initial - 5 * len(actions) * (TRAIN_BATCHES + CALIBRATION_BATCHES)
    minimum = max(768, 8 * (interface.horizon + 1))
    if (not permits_exploration(interface, floor) or not 0 < interface.features <= 256 or interface.horizon < 12
            or not 2 <= len(actions) <= 20 or training_end < BUDGET.fit + minimum):
        return response.run(environment, seed, floor, arm)

    world = ObservedTrials(expose_public(environment))
    reference = Controller(Representation(), interface.fallback)
    learned = dict(initial=None, records={}, cycles=[], tickets=[], alarms=[], probe_calibration=0,
                   layout_repair=[], completion_repair=[], response_monitors=[])
    first, calibration = {}, None
    initial_monitor = True
    try:
        release, _ = response.fit_offer(world, learned, reference, f"initial:{seed}", training_end, BUDGET.fit, 0,
                                        response_end=BUDGET.initial)
        monitor_seed, attempt = seed, ATTEMPT_OFFSET
        if release is not None:
            learned["initial"] = release[2]
        while release is not None:
            incumbent = release[0]
            pulses = structure.monitor_for(world, incumbent, monitor_seed, arm, first if initial_monitor else None)
            if initial_monitor and isinstance(pulses, temporal.InitialMonitor):
                calibration = pulses
            initial_monitor = False
            watch = ResponseWatch(incumbent.base, monitor_seed) if isinstance(incumbent.base, RecordedResponse) else None
            started = world.spent
            world.watch = watch
            try:
                monitor = Monitors(pulses, watch) if watch is not None else pulses
                attempt, alarm = deploy(world, *release, learned, TOTAL, monitor, attempt)
            finally:
                world.watch = None
            if watch is not None:
                learned["response_monitors"].append(dict(start=started, finish=world.spent, policy=release[2],
                                                         calibration=len(watch.ranks.scores), ready=watch.ready, signal=watch.time))
            end = min(TOTAL, world.spent + BUDGET.repair_total)
            if alarm is None or end - world.spent < BUDGET.repair_fit + minimum:
                break
            monitor_seed = f"repair:{seed}:{attempt}"
            release, attempt = structure.recheck(world, incumbent, learned, reference, monitor_seed, end, attempt)
            if release is None and end - world.spent >= BUDGET.repair_fit + minimum:
                if isinstance(incumbent.base, (GuardedCompletion, GuardedCounter, GuardedWrites)):
                    incumbent = None
                if incumbent is not None:
                    release, attempt = repair(world, learned, reference, monitor_seed, end, BUDGET.repair_fit, attempt, incumbent)
                else:
                    release, attempt = response.fit_offer(world, learned, reference, monitor_seed, end, BUDGET.repair_fit, attempt)
    except EnvelopeBreach:
        learned["alarms"].append(dict(time=world.spent, reward_only=False, stage="envelope"))
        if not learned["cycles"]:
            key = save(learned, reference)
            learned["cycles"].append(dict(start=0, finish=world.spent, policy=key, selected="retreat", bank={"retreat": key},
                                          screen={}, proof=empty_proof("unverified_envelope"), goals=0, states=0,
                                          retained=0, forecast=None, fit_interactions=world.spent))
    retreat_start = world.spent
    while world.spent < TOTAL:
        episode(world, TOTAL, reference)
    if calibration is not None:
        learned["probe_calibration"] = calibration.calibration_cost
    return dict(learned, spent=world.spent, blocked=environment.blocked, initial_monitor_ready=first.get("ready"),
                retreat_start=retreat_start)
