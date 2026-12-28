"""Measure the complete learn, audit, detect, and repair loop with inverse plans."""

import argparse
from functools import partial
from pathlib import Path
from random import Random
from statistics import mean

from confirmatory.study import write_csv
from wide_transfer.archive_companion_panel import TopSpinEpisodes
from wide_transfer.archived_fit import ArchivedFit
from wide_transfer.continual_evaluation import CHANGE_WINDOW, RECOVERY, TOTAL
from wide_transfer.core import episode
from wide_transfer.evidence_budget import BUDGET
from wide_transfer.inverse_fit import InverseFit, restore, uses_inverse
from wide_transfer.panel import REGIMES
from wide_transfer.repeated_action_panel import RepeatedActionEpisodes
from wide_transfer.spatial_panel import SpatialEpisodes
from wide_transfer.stochastic_decisions import run
from wide_transfer.study import ticket_at
from wide_transfer.verify_archive import verify_archive


WORLDS = {"cube": RepeatedActionEpisodes, "sliding_tiles": SpatialEpisodes, "top_spin": TopSpinEpisodes}
ARMS = {"archive": ArchivedFit, "inverse": InverseFit}
DRAWS = range(899970, 899974)
SHARDS = 2


def score(family, mode, seed, record):
    world = WORLDS[family](family, mode, 0, f"scoring:{seed}")
    try:
        horizon = world.interface.horizon
        if record is None:
            return world.interface.fixed_retreat
        policy = restore(record, horizon)
        return mean(episode(world, world.spent + horizon + 1, policy).returned for _ in range(32))
    finally:
        world.close()


def case(family, draw):
    seed = f"inverse-cycle:{family}:{draw}"
    switch = Random(f"edit:{seed}").randint(*CHANGE_WINDOW)
    cutoff = switch + RECOVERY
    for mode in REGIMES:
        for arm, model in ARMS.items():
            world = WORLDS[family](family, mode, switch, f"training:{seed}")
            try:
                factory = partial(model, previous={}, archives={})
                learned = run(world, f"learner:{seed}", TOTAL, fit_factory=factory)
                if learned["spent"] != TOTAL or learned["blocked"]:
                    raise ValueError("the development cycle violated the common interaction budget")
                floor = world.interface.fixed_retreat
            finally:
                world.close()
            key = learned["initial"] if mode == "stationary" else ticket_at(learned["tickets"], cutoff)
            record = learned["records"].get(key)
            alarms = [entry for entry in learned["alarms"] if switch <= entry["time"] <= cutoff and entry["stage"] != "audit"]
            certificates = [entry for entry in learned["cycles"] if switch <= entry["start"] <= entry["finish"] <= cutoff
                            and entry["proof"]["bound"] > 0]
            selection_cutoff = BUDGET.initial if mode == "stationary" else cutoff
            offered = any({"inverse_spatial", "inverse_archived"} & cycle.get("bank", {}).keys()
                          for cycle in learned["cycles"] if cycle["finish"] <= selection_cutoff)
            value = score(family, mode, seed, record)
            yield dict(family=family, regime=mode, draw=draw, arm=arm, switch=switch, live=record is not None,
                       inverse_live=uses_inverse(record), offered=offered,
                       early_alarm=bool(alarms and alarms[0]["time"] <= switch + 1024),
                       fresh_certificate=bool(certificates), value=value, gain=(value - floor) / (1 - floor))


def develop(family, shard, output):
    verify_archive()
    rows = [row for draw in DRAWS[shard::SHARDS] for row in case(family, draw)]
    output.mkdir(parents=True, exist_ok=True)
    write_csv(output / "draws.csv", rows)
    result = []
    for mode in REGIMES:
        for arm in ARMS:
            group = [r for r in rows if (r["regime"], r["arm"]) == (mode, arm)]
            result.append(dict(family=family, regime=mode, arm=arm, draws=len(group),
                               **{name: sum(r[name] for r in group) for name in
                                  ("live", "inverse_live", "offered", "early_alarm", "fresh_certificate")},
                               value=mean(r["value"] for r in group), gain=mean(r["gain"] for r in group)))
    write_csv(output / "inverse-cycle.csv", result)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--family", choices=WORLDS, required=True)
    parser.add_argument("--shard", type=int, choices=range(SHARDS), required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    develop(args.family, args.shard, args.output)
