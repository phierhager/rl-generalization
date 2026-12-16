"""Test checked availability in the complete monitored learning and repair loop."""

import argparse
from itertools import product
from pathlib import Path
from random import Random
from statistics import mean

from confirmatory.study import write_csv
from wide_transfer.availability_structure_development import WORLDS
from wide_transfer.certified_available_feedback import PROPOSAL, AvailableMemoryFit, restore, uses_availability
from wide_transfer.certified_feedback_study import lock as lock_feedback
from wide_transfer.certified_marker_memory import MarkerMemoryFit
from wide_transfer.continual_evaluation import CHANGE_WINDOW, EARLY, RECOVERY, TOTAL
from wide_transfer.core import episode
from wide_transfer.live_response_evaluation import ASSESSMENT_RESETS
from wide_transfer.live_response_study import lock as lock_live
from wide_transfer.live_success_memory_development import with_memory
from wide_transfer.panel import REGIMES
from wide_transfer.study import exposures, ticket_at
from wide_transfer.transport_learner import CheckedTrials
from wide_transfer.viability_discovery_development import public


DRAWS = range(1047800, 1047808)
SHARDS = 4
ARMS = ("original_feedback", "availability_feedback")


def assess(make, family, mode, seed, record, floor):
    if record is None:
        return floor
    source = public(make, family, mode, f"assessment:{seed}")
    try:
        world = CheckedTrials(source)
        horizon = world.interface.horizon
        policy = restore(record, horizon)
        values = [episode(world, world.spent + horizon + 1, policy).returned for _ in range(ASSESSMENT_RESETS)]
        if source.blocked:
            raise ValueError("the certified policy left its registered command catalogue")
        return mean(values)
    finally:
        source.close()


def case(family, mode, draw):
    make = WORLDS[family]
    seed = f"live-availability:{family}:{draw}"
    switch = Random(f"change:{seed}").randint(*CHANGE_WINDOW)
    cutoff = switch + RECOVERY
    for arm in ARMS:
        source = make(family, mode, switch, f"training:{seed}")
        try:
            floor = source.interface.fixed_retreat
            fit = AvailableMemoryFit if arm == "availability_feedback" else MarkerMemoryFit
            learned = with_memory(source, f"learner:{seed}", TOTAL, fit, restore)
            mixed = source.mixed_start
        finally:
            source.close()
        if learned["spent"] != TOTAL or learned["blocked"]:
            raise ValueError("the monitored comparison exceeded its registered interaction or action limits")
        records, tickets = learned["records"], learned["tickets"]
        key = learned["initial"] if mode == "stationary" else ticket_at(tickets, cutoff)
        initial, live = records.get(learned["initial"]), records.get(key)
        tests = exposures(tickets, learned["initial"], mode, switch, cutoff, mixed)
        envelope = any(event["stage"] == "envelope" and event["time"] <= cutoff for event in learned["alarms"])
        alarm = next((event for event in learned["alarms"] if switch < event["time"] <= switch + EARLY), None)
        repaired = alarm is not None and any(cycle.get("bank") and cycle["proof"]["bound"] > 0
                                              and alarm["time"] <= cycle["start"] <= cycle["finish"] <= cutoff
                                              for cycle in learned["cycles"])
        offered = any(PROPOSAL in cycle.get("bank", {}) for cycle in learned["cycles"] if cycle["finish"] <= cutoff)
        value = assess(make, family, mode, seed, live, floor)
        risky = bool(tests and (envelope or any("deadline" not in records[key] for key, _, _ in tests)))
        yield dict(family=family, regime=mode, draw=draw, arm=arm, switch=switch, cutoff=cutoff,
                   first=initial is not None, available_first=uses_availability(initial), offered=offered,
                   active=live is not None, availability_live=uses_availability(live), early_alarm=alarm is not None,
                   repaired=repaired, exposed=bool(tests), risky=risky, calibration_cost=learned["probe_calibration"],
                   released=value)


def study(family, shard, output):
    lock_live()
    lock_feedback()
    rows = [r for draw, mode in product(DRAWS[shard::SHARDS], REGIMES) for r in case(family, mode, draw)]
    output.mkdir(parents=True, exist_ok=True)
    write_csv(output / "draws.csv", rows)
    cells = []
    for mode, arm in product(REGIMES, ARMS):
        group = [r for r in rows if (r["regime"], r["arm"]) == (mode, arm)]
        cells.append(dict(family=family, regime=mode, arm=arm, draws=len(group),
                          **{key: sum(r[key] for r in group) for key in (
                              "first", "available_first", "offered", "active", "availability_live",
                              "early_alarm", "repaired", "exposed", "risky")},
                          **{key: mean(r[key] for r in group) for key in ("calibration_cost", "released")}))
    write_csv(output / "live-availability.csv", cells)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--family", choices=WORLDS, required=True)
    parser.add_argument("--shard", choices=range(SHARDS), type=int, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    study(args.family, args.shard, args.output)
