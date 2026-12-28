"""Compare the already-frozen repair rules on fresh Knapsack remapping draws."""

import argparse
from functools import cache
from itertools import product
from pathlib import Path
from random import Random
from statistics import mean

from confirmatory.study import write_csv
from wide_transfer import knapsack_available_study as registered
from wide_transfer.continual_evaluation import CHANGE_WINDOW, EARLY, MIDDLE, RECOVERY, TOTAL
from wide_transfer.live_partial_repair_development import ARMS as CONTEXT_ARMS
from wide_transfer.live_partial_repair_development import monitored, uses_identified_repair
from wide_transfer.partial_repair_evaluation import PartialRepairEvaluation
from wide_transfer.study import exposures, ticket_at
from wide_transfer.verify_partial_repair import verify_partial_repair


FAMILY, REGIME = "knapsack", "actions"
ARMS = ("registered", *CONTEXT_ARMS)
DRAWS = range(1053000, 1053008)
SMOKE_DRAW = 1053020
SHARDS = 4


def case(draw):
    source = registered.PANEL
    evaluator = PartialRepairEvaluation("knapsack-repair-development", registered.FAMILIES,
                                        registered.KnapsackEpisodes, registered.regimes, registered.oracle_upper)
    seed = f"knapsack-repair-development:{draw}"
    switch = Random(f"change:{seed}").randint(*CHANGE_WINDOW)
    cutoff = switch + RECOVERY
    initials, prefixes = set(), set()
    for arm in ARMS:
        if arm == "registered":
            learned, mixed = source.learn(FAMILY, REGIME, seed, switch, True)
        else:
            world = source.construct(FAMILY, REGIME, switch, f"training:{seed}")
            try:
                learned = monitored(world, f"learner:{seed}", arm)
                mixed = world.mixed_start
            finally:
                world.close()
            prefixes.add(learned["common_prefix"])
        if learned["spent"] != TOTAL or learned["blocked"]:
            raise ValueError("the repair comparison violated a protected interface limit")
        initials.add(learned["initial"])
        tickets, records = learned["tickets"], learned["records"]
        fresh = [cycle for cycle in learned["cycles"] if cycle.get("bank") and switch <= cycle["start"]
                 <= cycle["finish"] <= cutoff]
        early_alarm = any(switch < alarm["time"] <= switch + EARLY and alarm["stage"] != "audit" for alarm in learned["alarms"])
        envelope = any(alarm["stage"] == "envelope" and alarm["time"] <= cutoff for alarm in learned["alarms"])
        tested = exposures(tickets, learned["initial"], REGIME, switch, cutoff, mixed)
        possible_harm = bool(tested and (envelope or any("deadline" not in records[key] for key, _, _ in tested)))

        @cache
        def value(key):
            return evaluator.score(FAMILY, REGIME, seed, records.get(key))["value"]

        for lag in (MIDDLE, RECOVERY):
            key = ticket_at(tickets, switch + lag)
            assessed = [cycle for cycle in fresh if cycle["finish"] <= switch + lag]
            yield dict(family=FAMILY, regime=REGIME, draw=draw, arm=arm, lag=lag, initial=learned["initial"] or "",
                       common_prefix=learned.get("common_prefix") or "", before_change=ticket_at(tickets, switch - 1) is not None,
                       early_alarm=early_alarm, active=key is not None,
                       fresh=any(c["proof"]["bound"] > 0 for c in assessed), partial_live=uses_identified_repair(records.get(key)),
                       identified=max((c.get("identified", 0) for c in assessed), default=0),
                       probes=sum(c.get("probe_interactions", 0) for c in assessed),
                       potential_harm=possible_harm, released=value(key))
    if len(initials) != 1 or len(prefixes) != 1:
        raise ValueError("the comparison changed the fit before the matched repair intervention")


def study(shard, output, smoke):
    registered.lock()
    verify_partial_repair()
    draws = (SMOKE_DRAW,) if smoke else DRAWS[shard::SHARDS]
    rows = [row for draw in draws for row in case(draw)]
    cells = []
    for arm, lag in product(ARMS, (MIDDLE, RECOVERY)):
        group = [row for row in rows if (row["arm"], row["lag"]) == (arm, lag)]
        counts = ("before_change", "early_alarm", "active", "fresh", "partial_live", "potential_harm")
        cells.append(dict(family=FAMILY, regime=REGIME, arm=arm, lag=lag, draws=len(group),
                          **{key: sum(row[key] for row in group) for key in counts},
                          **{key: mean(row[key] for row in group) for key in ("identified", "probes", "released")}))
    output.mkdir(parents=True, exist_ok=True)
    write_csv(output / "draws.csv", rows)
    write_csv(output / "knapsack-repair.csv", cells)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--shard", type=int, choices=range(SHARDS), default=0)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--smoke", action="store_true")
    args = parser.parse_args()
    study(args.shard, args.output, args.smoke)
