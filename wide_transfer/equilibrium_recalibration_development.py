"""Reuse a fresh feedback certificate while recalibrating change detection."""

import argparse
from functools import cache
from itertools import product
from pathlib import Path
from random import Random
from statistics import mean
from unittest.mock import patch

from confirmatory.study import write_csv
from wide_transfer import equilibrium_feedback_loop as learner
from wide_transfer.continual_evaluation import CHANGE_WINDOW, EARLY, RECOVERY, TOTAL
from wide_transfer.equilibrium_feedback_development import WORLDS
from wide_transfer.equilibrium_feedback_online import score
from wide_transfer.live_response_learner import ARMS as MONITOR_ARMS, Monitor
from wide_transfer.paid_outcome_review import PayoffObserver
from wide_transfer.protected_monitor_development import (CALIBRATION_BATCHES, TRAIN_BATCHES, ResponseScores,
                                                        actions_to_probe, sample)
from wide_transfer.sequential_ranks import SequentialRanks
from wide_transfer.study import ticket_at


ARMS = ("serial", "interleaved")
REGIMES = ("stationary", "dynamics", "objective", "observation", "actions", "observation_then_actions")
DRAWS = range(1056200, 1056208)
SHARDS = 4
SMOKE = 1056220
FLAGS = ("recertified", "recalibrated", "clock_live", "final_live", "second_alarm", "paid_loss")
VALUES = ("clock_value", "final_value", "live_fraction")


class InterleavedMonitor:
    def __init__(self, world, seed, arm, trace):
        self.actions = actions_to_probe(world.interface)
        self.cap = 5 * len(self.actions)
        self.rng = Random(f"pulses-calibration:{seed}")
        self.seed, self.arm, self.trace = seed, arm, trace
        self.batches = []
        self.monitor = None

    def alarm(self, world):
        if self.monitor is not None:
            return self.monitor.alarm(world)
        self.batches.append(sample(world, self.actions, self.rng, world.spent + self.cap))
        if len(self.batches) == TRAIN_BATCHES + CALIBRATION_BATCHES:
            model = ResponseScores(self.batches[:TRAIN_BATCHES], self.actions)
            baseline = [model.score(batch) for batch in self.batches[TRAIN_BATCHES:]]
            columns = (0, 3 if self.arm == MONITOR_ARMS[0] else 2)
            lanes = {column: SequentialRanks(f"pulse-ranks:{self.seed}:{column}", [row[column] for row in baseline])
                     for column in columns}
            self.monitor = Monitor(model, self.actions, self.cap, Random(f"pulses-deployment:{self.seed}"), lanes)
            self.trace["ready"] = world.spent
        return False


def schedule_second_edit(environment, clock):
    reset, step = environment.reset, environment.step

    def change():
        if environment.spent >= clock:
            environment.regime, environment.switch = "actions", clock

    def reset_after_edit():
        change()
        return reset()

    def step_after_edit(command):
        change()
        return step(command)

    environment.reset, environment.step = reset_after_edit, step_after_edit


def compare(family, mode, draw):
    make = WORLDS[family]
    seed = f"equilibrium-recalibration:{family}:{draw}"
    edit = Random(f"change:{seed}").randint(*CHANGE_WINDOW)
    cutoff = edit + RECOVERY
    clock = edit + Random(f"independent-clock:{seed}").randint(EARLY, RECOVERY)
    repeated = mode == "observation_then_actions"
    second = edit + Random(f"second-edit:{seed}").randint(2500, 6000) if repeated else None
    first_mode = "observation" if repeated else mode
    base = None
    original_fit = learner.Monitor.fit
    for arm in ARMS:
        trace = {"start": None, "ready": None}

        def fit(world, key, monitor_arm):
            if key == f"equilibrium-repair:learner:{seed}":
                trace["start"] = world.spent
                if arm == "interleaved":
                    return InterleavedMonitor(world, key, monitor_arm, trace)
                monitor = original_fit(world, key, monitor_arm)
                trace["ready"] = world.spent
                return monitor
            return original_fit(world, key, monitor_arm)

        environment = make(family, first_mode, edit, f"training:{seed}")
        if repeated:
            schedule_second_edit(environment, second)
        ledger = PayoffObserver(environment)
        try:
            with patch.object(learner.Monitor, "fit", side_effect=fit):
                learned = learner.run(environment, f"learner:{seed}", environment.interface.early_exit_floor, True)
            if learned["spent"] != TOTAL or learned["blocked"]:
                raise ValueError("the recalibration arm exceeded its protected budget or used an invalid command")
        finally:
            environment.close()
        if arm == "serial":
            base = learned, ledger.paid, trace
        else:
            original, payments, trace_before = base
            start = trace["start"]
            if trace_before["start"] != start or (start is None and (learned != original or ledger.paid != payments)):
                raise ValueError("the matched arms diverged without entering the recalibration comparison")
            if start is not None and (learned["initial"] != original["initial"] or
                                      [p for p in ledger.paid if p.end <= start] != [p for p in payments if p.end <= start]):
                raise ValueError("the matched arms diverged before receiving the same repair certificate")

        records, tickets, cycles, alarms = (learned[k] for k in ("records", "tickets", "cycles", "alarms"))
        cert = next((item["finish"] for item in cycles if item.get("fresh_feedback") and item["proof"]["bound"] > 0), None)
        resumed = next((ticket["start"] for ticket in tickets if cert is not None and ticket["start"] >= cert), None)
        active = sum(max(0, min(cutoff, ticket["end"]) - max(edit, ticket["start"])) for ticket in tickets)
        near, final = ticket_at(tickets, clock), ticket_at(tickets, cutoff)

        @cache
        def value(at, key):
            regime = "actions" if repeated and at >= second else first_mode
            return score(make, family, regime, seed, records.get(key), ledger.floor)

        yield dict(family=family, regime=mode, draw=draw, arm=arm, edit=edit, reiteration=second, evaluation_clock=clock,
                   recertified=cert is not None and cert <= cutoff, recalibrated=trace["ready"] is not None and trace["ready"] <= cutoff,
                   recertified_at=cert, calibration_started=trace["start"], calibration_ready=trace["ready"], resumed_at=resumed,
                   clock_live=near is not None, final_live=final is not None, paid_loss=any(p.reward < ledger.floor for p in ledger.paid),
                   second_alarm=repeated and any(second < a["time"] <= second + EARLY for a in alarms),
                   clock_value=value(clock, near), final_value=value(cutoff, final), live_fraction=active / RECOVERY)


def study(family, shard, output, smoke):
    modes = ("observation", "observation_then_actions") if smoke else REGIMES
    draws = (SMOKE,) if smoke else DRAWS[shard::SHARDS]
    rows = [row for draw, mode in product(draws, modes) for row in compare(family, mode, draw)]
    cells = []
    for mode, arm in product(modes, ARMS):
        group = [r for r in rows if r["regime"] == mode and r["arm"] == arm]
        restarts = [r["resumed_at"] - r["recertified_at"] for r in group if r["resumed_at"] is not None]
        cells.append(dict(family=family, regime=mode, arm=arm, draws=len(group), mean_restart_delay=mean(restarts) if restarts else None,
                          **{field:sum(r[field] for r in group) for field in FLAGS},
                          **{field:mean(r[field] for r in group) for field in VALUES}))
    output.mkdir(parents=True, exist_ok=True)
    write_csv(output / "draws.csv", rows)
    write_csv(output / "equilibrium-recalibration.csv", cells)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--family", choices=WORLDS, required=True)
    parser.add_argument("--shard", type=int, choices=range(SHARDS), default=0)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--smoke", action="store_true")
    study(**vars(parser.parse_args()))
