"""Locate the unavailable parts of the registered sampled-clock window."""

import argparse
from importlib import import_module
from math import log, sqrt
from pathlib import Path
from statistics import mean

from confirmatory.study import write_csv
from wide_transfer.certified_feedback_switch_study import DRAWS
from wide_transfer.continual_evaluation import EARLY
from wide_transfer.live_response_mechanisms import ALARMS
from wide_transfer.monitored_stage_counts import verified_family
from wide_transfer.registered_clock_availability import intervals, summarize as clock_summary
from wide_transfer.study import ticket_at


PANELS = {
    "adaptive_novel": "wide_transfer.adaptive_novel_panel",
    "public_response": "wide_transfer.response_generalization_panel",
    "transport_response": "wide_transfer.transport_response_panel",
}
COHORTS, ALPHA = 9, .05
PHASES = ("live_policy", "upgrade_in_progress", "fit_in_progress", "after_positive_repair", "after_failed_repair",
          "alarm_without_repair", "no_initial_certificate", "inactive_at_edit", "other_gap")


def window(row, floor):
    clock = clock_summary(row, floor)
    learned, edit, cutoff = row["learner"], row["switch"], row["cutoff"]
    first, stop = edit + EARLY, cutoff + 1
    duration = stop - first
    tickets = learned["tickets"]
    active_at_edit = ticket_at(tickets, edit - 1) is not None
    cycles = [cycle for cycle in learned["cycles"] if cycle.get("bank") and cycle["start"] <= cycle["finish"]]
    updated = [cycle for cycle in cycles if cycle["start"] >= edit and not cycle.get("upgrade")]
    alarm = min((event["time"] for event in learned["alarms"] if edit < event["time"] < stop
                 and event["stage"] in ALARMS), default=stop)
    changes = {first, stop}
    for left, right, _ in intervals(tickets, first, stop):
        changes.update((left, right))
    for cycle in cycles:
        changes.update(time for time in (cycle["start"], cycle["finish"]) if first < time < stop)
    if first < alarm < stop:
        changes.add(alarm)

    def phase(at):
        if ticket_at(tickets, at) is not None:
            return "live_policy"
        work = [cycle for cycle in cycles if cycle["start"] <= at < cycle["finish"]]
        if any(cycle.get("upgrade") for cycle in work):
            return "upgrade_in_progress"
        if work:
            return "fit_in_progress"
        finished = [cycle for cycle in updated if cycle["finish"] <= at]
        if any(cycle["proof"]["bound"] > 0 for cycle in finished):
            return "after_positive_repair"
        if finished:
            return "after_failed_repair"
        if alarm <= at:
            return "alarm_without_repair"
        if learned["initial"] is None:
            return "no_initial_certificate"
        return "other_gap" if active_at_edit else "inactive_at_edit"

    times = sorted(changes)
    counts = dict.fromkeys(PHASES, 0)
    for start, end in zip(times, times[1:]):
        counts[phase(start)] += end - start
    fractions = {key: value / duration for key, value in counts.items()}
    if sum(counts.values()) != duration or fractions["live_policy"] != clock["availability"]:
        raise ValueError("the recorded stages do not partition the registered recovery window")
    return dict(clock, sampled_stage=phase(row["clock"]["time"]), cutoff_stage=phase(cutoff), **fractions)


def report(panel, family, directory, output):
    design = import_module(PANELS[panel])
    groups = verified_family(design, DRAWS, family, directory, window)
    stages, rows = [], []
    tail = ALPHA / (2 * COHORTS * (len(PHASES) - 1) * len(groups))
    for law, group in groups.items():
        rows.extend(sorted(group, key=lambda row: row["draw"]))
        for name in PHASES:
            gains = [row["payout_fraction_upper_point"] + (0. if name == "live_policy" else row[name]) for row in group]
            if any(gain > 1. + 1e-12 for gain in gains):
                raise ValueError("the improved stage and existing releases overlap")
            entry = dict(panel=panel, family=family, regime=law, stage=name, draws=len(group),
                         window_fraction=mean(row[name] for row in group),
                         sampled_draws=sum(row["sampled_stage"] == name for row in group),
                         cutoff_draws=sum(row["cutoff_stage"] == name for row in group),
                         gain_upper_with_stage=mean(gains))
            if name != "live_policy":
                for target in (.8, .9):
                    margin = mean(target * row["oracle_witness_gain"] - gain for row, gain in zip(group, gains, strict=True))
                    lower = margin - (1 + target) * sqrt(log(1 / tail) / (2 * len(group)))
                    entry[f"shortfall_lower_{int(100 * target)}"] = lower
                    entry[f"shortfall_{int(100 * target)}"] = lower > 0
            stages.append(entry)
    output.mkdir(parents=True, exist_ok=True)
    write_csv(output / "draws.csv", rows)
    write_csv(output / "cells.csv", stages)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--panel", choices=PANELS, required=True)
    parser.add_argument("--family", required=True)
    parser.add_argument("--input", type=Path, dest="directory", required=True)
    parser.add_argument("--output", type=Path, required=True)
    report(**vars(parser.parse_args()))
