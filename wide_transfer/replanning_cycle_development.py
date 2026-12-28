"""Compare model-local repairs inside the complete audited decision loop."""

import argparse
from functools import partial
from pathlib import Path
from random import Random
from statistics import mean

from confirmatory.study import write_csv
from wide_transfer.continual_evaluation import CHANGE_WINDOW, RECOVERY, TOTAL
from wide_transfer.core import episode
from wide_transfer.inverse_fit import InverseFit
from wide_transfer.local_replan_development import WORLDS
from wide_transfer.panel import REGIMES
from wide_transfer.replanning_fit import ReplanningFit, restore, uses_replanning
from wide_transfer.stochastic_decisions import run
from wide_transfer.study import ticket_at
from wide_transfer.verify_archive import verify_archive


ARMS = {"inverse": InverseFit, "replanning": ReplanningFit}
DRAWS = range(900100, 900104)
SHARDS = 2


def assess(constructor, family, mode, seed, record):
    world = constructor(family, mode, 0, f"evaluation:{seed}")
    try:
        floor, horizon = world.interface.fixed_retreat, world.interface.horizon
        if record is None:
            return floor, 0.0
        candidate = restore(record, horizon)
        value = mean(episode(world, world.spent + horizon + 1, candidate).returned for _ in range(32))
        return value, (value - floor) / (1 - floor)
    finally:
        world.close()


def case(family, draw):
    constructor = WORLDS[family]
    seed = f"replanning-cycle:{family}:{draw}"
    switch = Random(f"change:{seed}").randint(*CHANGE_WINDOW)
    cutoff = switch + RECOVERY
    for mode in REGIMES:
        for arm, fit in ARMS.items():
            source = constructor(family, mode, switch, f"training:{seed}")
            try:
                factory = partial(fit, previous={}, archives={})
                learned = run(source, f"learner:{seed}", TOTAL, fit_factory=factory)
                if learned["spent"] != TOTAL or learned["blocked"]:
                    raise ValueError("the replanning learner violated the common interaction budget")
            finally:
                source.close()
            key = learned["initial"] if mode == "stationary" else ticket_at(learned["tickets"], cutoff)
            record = learned["records"].get(key)
            after_edit = [event for event in learned["alarms"] if switch <= event["time"] <= cutoff]
            fresh = [cycle for cycle in learned["cycles"] if switch <= cycle["start"] <= cycle["finish"] <= cutoff]
            value, gain = assess(constructor, family, mode, seed, record)
            yield dict(family=family, regime=mode, draw=draw, arm=arm, switch=switch, live=record is not None,
                       replanning_live=uses_replanning(record), tested_response_alarm=any(e["stage"] == "response_frequency" for e in after_edit),
                       guard_alarm=any(e["stage"] == "guard" for e in after_edit),
                       envelope_alarm=any(e["stage"] == "envelope" for e in after_edit),
                       replan_certificate=any(c["proof"]["bound"] > 0 and uses_replanning(learned["records"].get(c["policy"]))
                                              for c in fresh), value=value, gain=gain)


def develop(family, shard, output):
    verify_archive()
    rows = [row for draw in DRAWS[shard::SHARDS] for row in case(family, draw)]
    output.mkdir(parents=True, exist_ok=True)
    write_csv(output / "draws.csv", rows)
    summary = []
    for mode in REGIMES:
        for arm in ARMS:
            group = [r for r in rows if (r["regime"], r["arm"]) == (mode, arm)]
            counts = {name: sum(r[name] for r in group) for name in
                      ("live", "replanning_live", "tested_response_alarm", "guard_alarm", "envelope_alarm", "replan_certificate")}
            summary.append(dict(family=family, regime=mode, arm=arm, draws=len(group),
                                value=mean(r["value"] for r in group), gain=mean(r["gain"] for r in group), **counts))
    write_csv(output / "replanning-cycle.csv", summary)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--family", choices=WORLDS, required=True)
    parser.add_argument("--shard", type=int, choices=range(SHARDS), required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    develop(args.family, args.shard, args.output)
