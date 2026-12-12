"""Test whether earlier public-response alarms leave more time to recertify."""

import argparse
from itertools import product
from pathlib import Path
from random import Random

from confirmatory.study import write_csv
from online_study.learning import Controller, Representation
from wide_transfer import motion_portfolio_learner as motion
from wide_transfer.continual_evaluation import EARLY, RECOVERY
from wide_transfer.core import episode
from wide_transfer.evidence_budget import BUDGET
from wide_transfer.live_response_learner import ATTEMPT_OFFSET, deploy, save
from wide_transfer.paid_outcome_review import PayoffObserver
from wide_transfer.panel import REGIMES
from wide_transfer.public_feedback_windows_development import check, prepare
from wide_transfer.public_readout_development import PublicVector, expose_public
from wide_transfer.public_response_alarm_development import PREFIX, innovation
from wide_transfer.public_response_development import FAMILIES, LAWS, construct, enforced_floor
from wide_transfer.public_response_evaluation import PublicResponseEvaluation
from wide_transfer.public_response_learner import fit_offer, kind
from wide_transfer.public_response_policy import RecordedResponse
from wide_transfer.sequential_ranks import SequentialRanks
from wide_transfer.stabilizable_feedback_development import WORLDS
from wide_transfer.study import ticket_at
from wide_transfer.transport_learner import CheckedTrials
from wide_transfer.verify_public_response import verify


DRAWS, SHARDS = range(1071000, 1071008), 4
ARMS = ("payout", "payout_and_response")
AUDIT, CALIBRATION, BUDGET_TOTAL = 4096, 16, 20480
SWITCH = 9217, 10495


def value(feedback, observation, previous, action, result):
    if action in feedback.indices and isinstance(observation, PublicVector) and isinstance(result.observation, PublicVector):
        return innovation(feedback, observation, previous, action, result.observation)[0]
    return 0.


def trial_score(trial, feedback):
    previous, observation, scores = -1, trial.observation, []
    for _, action, result in trial.trace[:PREFIX]:
        scores.append(value(feedback, observation, previous, action, result))
        previous, observation = action, result.observation
    return max(scores, default=0.)


class ResponseAlarm:
    cap = 0

    def __init__(self, feedback, seed, calibration):
        self.feedback = feedback
        self.ranks = SequentialRanks(f"live-response-rank:{seed}", calibration)
        self.time = None

    def alarm(self, _world):
        return self.time is not None

    def reset(self, observation):
        self.previous, self.observation, self.scores = -1, observation, []

    def step(self, action, result, time):
        if len(self.scores) < PREFIX and self.time is None:
            self.scores.append(value(self.feedback, self.observation, self.previous, action, result))
            self.previous, self.observation = action, result.observation
            if (len(self.scores) == PREFIX or result.done) and self.ranks.observe(max(self.scores)) >= 20:
                self.time = time


class ObservedTrials(CheckedTrials):
    watch = None

    def reset(self):
        initial = super().reset()
        if self.watch is not None:
            self.watch.reset(initial)
        return initial

    def step(self, action):
        executed, outcome = super().step(action)
        if self.watch is not None:
            self.watch.step(executed, outcome, self.spent)
        return executed, outcome


def fit(family, seed):
    make = WORLDS[family]
    _, candidates, cost = prepare(make, family, "stationary", seed)
    results = {name: check(make, family, "stationary", seed, option, cost)[:2] + (forecast,)
               for name, (option, supported, forecast) in candidates.items() if supported}
    name = min(results, key=results.get, default=None)
    return RecordedResponse.restore(RecordedResponse.capture(candidates[name][0].base).record()) if name else None


def run(panel, family, regime, seed, switch, arm, candidate, *, repair=fit_offer):
    source = expose_public(construct(family, regime, switch, f"live:{seed}"))
    try:
        ledger = PayoffObserver(source)
        world = ObservedTrials(source)
        reference = Controller(Representation(), world.interface.fallback)
        learned = dict(initial=None, records={}, cycles=[], tickets=[], alarms=[], probe_calibration=0,
                       layout_repair=[], completion_repair=[])
        watch = monitor_time = None
        calibrated = 0
        first_fit = False
        if candidate is not None:
            proof = motion.certify(world, candidate, reference, AUDIT, 1)
            if proof["bound"] > 0:
                first_fit = True
                key = save(learned, candidate)
                learned["initial"] = key
                start_calibration = world.spent
                scores = [trial_score(episode(world, SWITCH[0], candidate), candidate.base) for _ in range(CALIBRATION)]
                calibrated = world.spent - start_calibration
                if arm == "payout_and_response":
                    watch = ResponseAlarm(candidate.base, seed, scores)
                monitor_time = world.spent
                if monitor_time >= SWITCH[0]:
                    raise ValueError("the independent calibration overlaps a possible change")
                release, attempt = (candidate, proof, key), ATTEMPT_OFFSET
                repaired = False
                while release is not None:
                    world.watch = watch if not repaired else None
                    attempt, event = deploy(world, *release, learned, BUDGET_TOTAL, world.watch, attempt)
                    world.watch = None
                    end = min(BUDGET_TOTAL, world.spent + BUDGET.repair_total)
                    minimum = max(768, 8 * (world.interface.horizon + 1))
                    if event is None or end - world.spent < BUDGET.repair_fit + minimum:
                        break
                    repair_seed = f"live-innovation-repair:{seed}:{attempt}"
                    release, attempt = repair(world, learned, reference, repair_seed, end, BUDGET.repair_fit, attempt, release[0])
                    repaired = True
        if source.blocked:
            raise ValueError("the live response experiment used an unavailable command")
        losses = sum(row.reward < ledger.floor for row in ledger.paid)
    finally:
        source.close()

    clock = switch + Random(f"recovery-clock:{seed}").randint(EARLY, RECOVERY)
    cutoff = switch + RECOVERY
    values = {}
    for name, time in (("sampled", clock), ("final", cutoff)):
        key = ticket_at(learned["tickets"], time)
        record = learned["records"].get(key)
        values[name] = panel.score(family, regime, seed, record)["value"]
        values[f"{name}_response"] = bool(kind(record))
    event = next((alarm for alarm in learned["alarms"] if switch <= alarm["time"] <= cutoff), None)
    repairs = [cycle["finish"] for cycle in learned["cycles"] if "bank" in cycle
               and switch <= cycle["start"] <= cycle["finish"] <= cutoff and cycle["proof"]["bound"] > 0]
    return dict(released=first_fit, calibrated=calibrated, monitor_start=monitor_time, edit=switch, clock=clock,
                first_signal=watch.time if watch is not None else None, first_withdrawal=event["time"] if event else None,
                false_withdrawal=any(regime == "stationary" or event["time"] < switch for event in learned["alarms"]),
                recertified=min(repairs, default=None), paid_losses=losses, spent=world.spent, **values)


def study(family, shard, output):
    verify()
    if not 0 <= shard < SHARDS:
        raise ValueError("out-of-range live feedback response shard")
    panel = PublicResponseEvaluation("live-response-alarm", FAMILIES, construct, LAWS.__getitem__, lambda *_: (.25, 1.), enforced_floor)
    rows = []
    for draw in DRAWS[shard::SHARDS]:
        seed = f"live-response-alarm:{family}:{draw}"
        policy = fit(family, seed)
        switch = Random(f"change:{seed}").randint(*SWITCH)
        for regime, arm in product(REGIMES, ARMS):
            values = run(panel, family, regime, seed, switch, arm, policy)
            rows.append(dict(family=family, regime=regime, draw=draw, arm=arm, **values))
    output.mkdir(parents=True, exist_ok=True)
    write_csv(output / "draws.csv", rows)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--family", required=True, choices=WORLDS)
    parser.add_argument("--shard", required=True, type=int)
    parser.add_argument("--output", required=True, type=Path)
    study(**vars(parser.parse_args()))
