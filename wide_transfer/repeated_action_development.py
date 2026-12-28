"""Test a common low-complexity exploration and controller portfolio."""

import argparse
from pathlib import Path
from random import Random
from statistics import mean

from confirmatory.study import write_csv
from wide_transfer.continual_evaluation import CHANGE_WINDOW, RECOVERY, TOTAL
from wide_transfer.repair_window_development import FAMILIES as KNOWN, environment as known_environment
from wide_transfer.repeated_action_fit import RepeatedActionFit, repeated
from wide_transfer.structured_decisions import run
from wide_transfer.structured_evaluation import StructuredEvaluation
from wide_transfer.structured_fit import StructuredFit
from wide_transfer.structured_panel import FAMILIES as SEVENTH, StructuredEpisodes
from wide_transfer.study import ticket_at


FAMILIES = {"freeway": SEVENTH["freeway"], "reacher": SEVENTH["reacher"], "babyai": KNOWN["babyai"]}
REGIMES = ("stationary", "actions")
ARMS = ("structured", "repeated_actions")
DRAWS = range(890000, 890016)


def environment(family, regime, switch, seed):
    constructor = known_environment if family == "babyai" else StructuredEpisodes
    return constructor(family, regime, switch, seed)


SCORING = StructuredEvaluation("repeated-action-development", FAMILIES, environment, lambda family: REGIMES)


def case(family, regime, draw, arm):
    seed = f"repeated-action:{family}:{draw}"
    switch = Random(seed).randint(*CHANGE_WINDOW)
    cutoff = switch + RECOVERY
    world = environment(family, regime, switch, f"training:{seed}")
    try:
        fit = RepeatedActionFit if arm == "repeated_actions" else StructuredFit
        learned = run(world, f"learner:{seed}", TOTAL, fit_factory=fit)
    finally:
        world.close()
    if learned["spent"] != TOTAL or learned["blocked"]:
        raise ValueError("a repeated-action comparison violated the interaction cap")
    checkpoint = learned["initial"] if regime == "stationary" else ticket_at(learned["tickets"], cutoff)
    record = learned["records"].get(checkpoint)
    relevant = [cycle for cycle in learned["cycles"] if "bank" in cycle and cycle["finish"] <= cutoff]
    value = SCORING.score(family, regime, seed, record)["value"]
    return dict(family=family, regime=regime, draw=draw, arm=arm, discovered=learned["cycles"][0]["goals"] > 0,
                proposed=any("repeated_action" in cycle["bank"] for cycle in relevant),
                live=checkpoint is not None, repeated=repeated(record), value=value,
                envelope_harm=sum(alarm["stage"] == "envelope" and alarm["time"] <= cutoff for alarm in learned["alarms"]))


def develop(family, shard, output):
    rows = [case(family, regime, draw, arm) for draw in DRAWS[shard::2] for regime in REGIMES for arm in ARMS]
    output.mkdir(parents=True, exist_ok=True)
    write_csv(output / "draws.csv", rows)
    summary = []
    for regime in REGIMES:
        for arm in ARMS:
            group = [row for row in rows if row["regime"] == regime and row["arm"] == arm]
            summary.append(dict(family=family, regime=regime, arm=arm, draws=len(group), value=mean(r["value"] for r in group),
                                **{field: sum(row[field] for row in group) for field in
                                   ("discovered", "proposed", "live", "repeated", "envelope_harm")}))
    write_csv(output / "repeated-action.csv", summary)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--family", choices=FAMILIES, required=True)
    parser.add_argument("--shard", type=int, choices=range(2), required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    develop(args.family, args.shard, args.output)
