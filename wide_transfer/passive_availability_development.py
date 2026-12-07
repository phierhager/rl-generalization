"""Observe completed exploration episodes without changing a fit when no rule activates."""

import argparse
from itertools import product
from pathlib import Path
from random import Random
from statistics import mean

from confirmatory.study import write_csv
from online_study.experiment import identifier
from wide_transfer.availability_structure_development import MatchedFields, WORLDS, matched_blocks
from wide_transfer.certified_available_feedback import (
    DISCOVERY_TIMES, PROPOSAL, AvailableMemoryFit, restore, uses_availability,
)
from wide_transfer.certified_feedback_study import lock as lock_feedback
from wide_transfer.certified_marker_memory import MarkerMemoryFit
from wide_transfer.continual_evaluation import CHANGE_WINDOW, EARLY, RECOVERY, TOTAL
from wide_transfer.live_availability_development import assess
from wide_transfer.live_response_study import lock as lock_live
from wide_transfer.live_success_memory_development import with_memory
from wide_transfer.study import ticket_at
from wide_transfer.viability_discovery_development import records


DRAWS = range(1049900, 1049908)
SHARDS = 4
ARMS = ("original", "split_availability", "passive_availability")
MODES = ("stationary", "dynamics", "observation", "actions")


class ObserveAtReset:
    def __init__(self, world, fit):
        self.world, self.fit, self.active = world, fit, world

    def __getattr__(self, name):
        return getattr(self.world, name)

    def reset(self):
        self.fit.measure(self.world)
        routed = self.fit.routed
        self.active = routed if routed is not None and routed.models else self.world
        return self.active.reset()

    def step(self, action):
        return self.active.step(action)

    def truncate(self):
        self.active.truncate()


class PassiveAvailabilityFit(AvailableMemoryFit):
    def measure(self, world):
        floor, fallback = world.interface.fixed_retreat, world.interface.fallback
        while self.routed is None and self.next_measurement < len(DISCOVERY_TIMES):
            boundary = self.first_interaction + DISCOVERY_TIMES[self.next_measurement]
            if world.spent < boundary:
                break
            self.next_measurement += 1
            evidence = tuple(records(self.trials, floor, fallback))
            models, _ = matched_blocks(evidence, self.actions) if evidence else ((), 0)
            if models:
                self.routed = MatchedFields(world, self.actions, models, self.seed)

    def advance(self, world, limit, effort):
        if self.first_interaction is None:
            self.first_interaction = world.spent
        if self.routed is not None:
            self.routed.world = world
        MarkerMemoryFit.advance(self, ObserveAtReset(world, self), limit, effort)
        self.measure(world)


FIT = {"original": MarkerMemoryFit, "split_availability": AvailableMemoryFit,
       "passive_availability": PassiveAvailabilityFit}


def case(family, mode, draw):
    make = WORLDS[family]
    seed = f"passive-availability:{family}:{draw}"
    change = Random(f"change:{seed}").randint(*CHANGE_WINDOW)
    cutoff = change + RECOVERY
    paired = []
    for arm in ARMS:
        source = make(family, mode, change, f"training:{seed}")
        instances = []

        def fit(*args, **kwargs):
            instance = FIT[arm](*args, **kwargs)
            instances.append(instance)
            return instance

        try:
            floor = source.interface.fixed_retreat
            learned = with_memory(source, f"learner:{seed}", TOTAL, fit, restore)
            if learned["spent"] != TOTAL or learned["blocked"]:
                raise ValueError("an availability comparison violated the protected command or time budget")
            activated = any(getattr(instance, "routed", None) is not None for instance in instances)
        finally:
            source.close()
        key = learned["initial"] if mode == "stationary" else ticket_at(learned["tickets"], cutoff)
        offered = any(PROPOSAL in cycle.get("bank", {}) for cycle in learned["cycles"] if cycle["finish"] <= cutoff)
        record = learned["records"].get(key)
        alarm = any(change < e["time"] <= change + EARLY for e in learned["alarms"])
        paired.append(dict(family=family, regime=mode, draw=draw, arm=arm, trace=identifier(learned),
                           activated=activated, offered=offered, approved=key is not None,
                           availability_live=uses_availability(record), alarm=alarm,
                           released=assess(make, family, mode, seed, record, floor)))
    baseline = paired[0]["trace"]
    for row in paired:
        row["same_as_original"] = row["trace"] == baseline
    if not paired[-1]["activated"] and not paired[-1]["same_as_original"]:
        raise ValueError("passive observation changed the original record without activating a rule")
    return paired


def study(family, shard, output):
    lock_live()
    lock_feedback()
    rows = [row for draw, mode in product(DRAWS[shard::SHARDS], MODES) for row in case(family, mode, draw)]
    cells = []
    for mode, arm in product(MODES, ARMS):
        group = [row for row in rows if (row["regime"], row["arm"]) == (mode, arm)]
        cells.append(dict(family=family, regime=mode, arm=arm, draws=len(group),
                          released=mean(row["released"] for row in group),
                          **{key: sum(row[key] for row in group) for key in (
                              "activated", "offered", "approved", "availability_live", "alarm", "same_as_original")}))
    output.mkdir(parents=True, exist_ok=True)
    write_csv(output / "draws.csv", rows)
    write_csv(output / "passive-availability.csv", cells)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--family", choices=WORLDS, required=True)
    parser.add_argument("--shard", choices=range(SHARDS), type=int, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    study(args.family, args.shard, args.output)
