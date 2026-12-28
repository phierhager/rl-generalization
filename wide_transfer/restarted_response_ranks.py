"""Test whether a fixed response score can monitor a freshly certified law immediately."""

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
from wide_transfer.equilibrium_recalibration_development import InterleavedMonitor, schedule_second_edit
from wide_transfer.live_response_learner import Monitor
from wide_transfer.paid_outcome_review import PayoffObserver
from wide_transfer.sequential_ranks import SequentialRanks
from wide_transfer.study import ticket_at


ARMS = ("serial_refit", "interleaved_refit", "restart_ranks")
REGIMES = ("stationary", "observation", "observation_then_actions")
DRAWS = range(1057100, 1057108)
SMOKE = 1057120
SHARDS = 4
FLAGS = ("reopened", "ready_by_cutoff", "live_before_second", "second_alarm", "stationary_alarm",
         "clock_live", "final_live", "paid_loss")
VALUES = ("clock_value", "final_value", "live_fraction")


def restart(old, seed):
    lanes = {column: SequentialRanks(f"pulse-ranks:{seed}:{column}", []) for column in old.lanes}
    return Monitor(old.model, old.actions, old.cap, Random(f"pulses-calibration:{seed}"), lanes)


def compare(family, regime, draw):
    seed = f"restarted-response-ranks:{family}:{draw}"
    edit = Random(f"change:{seed}").randint(*CHANGE_WINDOW)
    cutoff = edit + RECOVERY
    clock = edit + Random(f"independent-clock:{seed}").randint(EARLY, RECOVERY)
    multiple = regime == "observation_then_actions"
    second = edit + Random(f"second-edit:{seed}").randint(4000, 7600) if multiple else None
    first_mode = "observation" if multiple else regime
    make = WORLDS[family]
    first_fit = learner.Monitor.fit
    serial = None

    for arm in ARMS:
        original = None
        trace = {"start": None, "ready": None}

        def fit(world, key, monitor_arm):
            nonlocal original
            if original is None:
                original = first_fit(world, key, monitor_arm)
                return original
            trace["start"] = world.spent
            if arm == "interleaved_refit":
                return InterleavedMonitor(world, key, monitor_arm, trace)
            if arm == "restart_ranks":
                trace["ready"] = world.spent
                return restart(original, key)
            formed = first_fit(world, key, monitor_arm)
            trace["ready"] = world.spent
            return formed

        environment = make(family, first_mode, edit, f"training:{seed}")
        if multiple:
            schedule_second_edit(environment, second)
        observer = PayoffObserver(environment)
        try:
            with patch.object(learner.Monitor, "fit", side_effect=fit):
                learned = learner.run(environment, f"learner:{seed}", environment.interface.early_exit_floor, True)
            if learned["spent"] != TOTAL or environment.blocked:
                raise ValueError("the response comparison violated the matched protected interface")
        finally:
            environment.close()
        if arm == ARMS[0]:
            serial = learned, trace, observer.paid
        else:
            baseline, original_trace, paid = serial
            start = trace["start"]
            if start != original_trace["start"]:
                raise ValueError("the matched arms reached different fresh-repair clocks")
            if start is None and (baseline != learned or paid != observer.paid):
                raise ValueError("the matched arms diverged without a fresh response monitor")
            if start is not None and ([p for p in paid if p.end <= start] != [p for p in observer.paid if p.end <= start]):
                raise ValueError("the response comparison changed payouts before the intervention")

        tickets, records, alarms = (learned[k] for k in ("tickets", "records", "alarms"))
        near, final = ticket_at(tickets, clock), ticket_at(tickets, cutoff)

        @cache
        def value(at, released):
            mode = "actions" if multiple and at >= second else first_mode
            return score(make, family, mode, seed, records.get(released), observer.floor)

        active = sum(max(0, min(cutoff, ticket["end"]) - max(edit, ticket["start"])) for ticket in tickets)
        second_alive = multiple and ticket_at(tickets, second - 1) is not None
        second_signal = multiple and any(second < alarm["time"] <= second + EARLY for alarm in alarms)
        station_stop = regime == "stationary" and any(edit < alarm["time"] <= cutoff for alarm in alarms)
        yield dict(family=family, regime=regime, draw=draw, arm=arm, edit=edit, second=second,
                   evaluation_clock=clock, calibration_start=trace["start"], calibration_ready=trace["ready"],
                   reopened=trace["start"] is not None, ready_by_cutoff=trace["ready"] is not None and trace["ready"] <= cutoff,
                   live_before_second=second_alive, second_alarm=second_signal, stationary_alarm=station_stop,
                   clock_live=near is not None, final_live=final is not None, clock_value=value(clock, near),
                   final_value=value(cutoff, final), live_fraction=active / RECOVERY,
                   paid_loss=any(payment.reward < observer.floor for payment in observer.paid))


def study(family, shard, output, smoke):
    draws = (SMOKE,) if smoke else DRAWS[shard::SHARDS]
    regimes = ("observation", "observation_then_actions") if smoke else REGIMES
    rows = [row for draw, regime in product(draws, regimes) for row in compare(family, regime, draw)]
    cells = []
    for regime, arm in product(regimes, ARMS):
        group = [row for row in rows if (row["regime"], row["arm"]) == (regime, arm)]
        cells.append(dict(family=family, regime=regime, arm=arm, draws=len(group),
                          **{key: sum(row[key] for row in group) for key in FLAGS},
                          **{key: mean(row[key] for row in group) for key in VALUES}))
    output.mkdir(parents=True, exist_ok=True)
    write_csv(output / "draws.csv", rows)
    write_csv(output / "restarted-response-ranks.csv", cells)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--family", choices=WORLDS, required=True)
    parser.add_argument("--shard", type=int, choices=range(SHARDS), default=0)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--smoke", action="store_true")
    study(**vars(parser.parse_args()))
