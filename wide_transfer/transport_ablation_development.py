"""Measure the recovery effect of action transport on matched trajectories."""

import argparse
from pathlib import Path
from random import Random
from statistics import mean
from unittest.mock import patch

from confirmatory.study import write_csv
from wide_transfer import structured_decisions
from wide_transfer.continual_evaluation import CHANGE_WINDOW, RECOVERY, TOTAL
from wide_transfer.repair_window_development import FAMILIES as KNOWN, environment as known_environment
from wide_transfer.structured_evaluation import StructuredEvaluation
from wide_transfer.structured_fit import StructuredFit
from wide_transfer.structured_panel import FAMILIES as SEVENTH, StructuredEpisodes
from wide_transfer.study import ticket_at


FAMILIES = {"taxi": KNOWN["taxi"], "reacher": SEVENTH["reacher"]}
DRAWS = range(891000, 891016)
REGIME = "actions"
ARMS = ("transport", "no_transport")


def environment(family, regime, switch, seed):
    constructor = known_environment if family == "taxi" else StructuredEpisodes
    return constructor(family, regime, switch, seed)


SCORING = StructuredEvaluation("transport-ablation-development", FAMILIES, environment, lambda family: (REGIME,))


def case(family, draw, arm):
    seed = f"transport-ablation:{family}:{draw}"
    switch = Random(seed).randint(*CHANGE_WINDOW)
    cutoff = switch + RECOVERY
    world = environment(family, REGIME, switch, f"training:{seed}")
    original = structured_decisions.repair_proposal

    def propose(current, incumbent, past, end):
        if arm == "no_transport" and current.spent >= switch:
            return None
        return original(current, incumbent, past, end)

    try:
        with patch.object(structured_decisions, "repair_proposal", propose):
            learned = structured_decisions.run(world, f"learner:{seed}", TOTAL, fit_factory=StructuredFit)
    finally:
        world.close()
    if learned["spent"] != TOTAL or learned["blocked"]:
        raise ValueError("a transport comparison violated the interaction cap")
    records, tickets = learned["records"], learned["tickets"]
    recovery = ticket_at(tickets, cutoff)
    fresh = [cycle for cycle in learned["cycles"] if "bank" in cycle and switch <= cycle["start"] and cycle["finish"] <= cutoff]
    used = any(cycle["selected"] == "transport" and cycle["proof"]["bound"] > 0 for cycle in fresh)
    value = SCORING.score(family, REGIME, seed, records.get(recovery))["value"]
    return dict(family=family, draw=draw, arm=arm, initial=learned["initial"], live_at_change=ticket_at(tickets, switch) is not None,
                live_at_recovery=recovery is not None, transported=used, value=value,
                active_clock=sum(max(0, min(cutoff, ticket["end"]) - max(switch, ticket["start"]))
                                 for ticket in tickets) / RECOVERY,
                envelope_alarm=any(alarm["stage"] == "envelope" and alarm["time"] <= cutoff for alarm in learned["alarms"]))


def develop(family, shard, output):
    pairs = [tuple(case(family, draw, arm) for arm in ARMS) for draw in DRAWS[shard::2]]
    if any(transport["initial"] != control["initial"] for transport, control in pairs):
        raise ValueError("a transport ablation altered the initial controller")
    differences = [left["value"] - right["value"] for left, right in pairs]
    output.mkdir(parents=True, exist_ok=True)
    write_csv(output / "draws.csv", [row for pair in pairs for row in pair])
    summary = []
    for i, arm in enumerate(ARMS):
        rows = [pair[i] for pair in pairs]
        summary.append(dict(family=family, arm=arm, draws=len(rows), value=mean(r["value"] for r in rows),
                            paired_delta=mean(differences) if i == 0 else None,
                            active_clock=mean(r["active_clock"] for r in rows),
                            **{field: sum(row[field] for row in rows) for field in
                               ("live_at_change", "live_at_recovery", "transported", "envelope_alarm")}))
    write_csv(output / "transport-ablation.csv", summary)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--family", choices=FAMILIES, required=True)
    parser.add_argument("--shard", type=int, choices=range(2), required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    develop(args.family, args.shard, args.output)
