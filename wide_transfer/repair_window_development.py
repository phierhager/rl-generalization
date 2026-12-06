"""Compare time spent in a single repair attempt under the same interaction cap."""

import argparse
from dataclasses import replace
from pathlib import Path
from random import Random
from statistics import mean, median

from confirmatory.study import write_csv
from wide_transfer.continual_evaluation import CHANGE_WINDOW, RECOVERY, TOTAL
from wide_transfer.continual_panel import ContinualEpisodes, FAMILIES as CONTINUAL_FAMILIES
from wide_transfer.evidence_budget import BUDGET
from wide_transfer.spatial_goal import SpatialToken
from wide_transfer.structured_decisions import run
from wide_transfer.structured_evaluation import StructuredEvaluation
from wide_transfer.structured_fit import StructuredFit
from wide_transfer.study import ticket_at
from wide_transfer.transport_panel import FAMILIES as TRANSPORT_FAMILIES, TransportEpisodes


FAMILIES = {"taxi": TRANSPORT_FAMILIES["taxi"], "babyai": CONTINUAL_FAMILIES["babyai"]}
REGIMES = ("objective", "actions")
DRAWS = range(884000, 884016)
WINDOWS = (4096, 8192)


def environment(family, regime, switch, seed):
    if family == "taxi":
        return TransportEpisodes(family, regime, switch, seed)
    world = ContinualEpisodes(family, regime, switch, seed)
    native_read, cache = world.task.read, {}

    def view(observation, mode, shifted):
        token = native_read(observation, mode, shifted)
        if token not in cache:
            instruction = "" if mode == "observation" and shifted else observation["mission"]
            cache[token] = SpatialToken(token, observation["image"], observation["direction"], instruction)
        return cache[token]

    world.task.read = view
    return world


SCORING = StructuredEvaluation("repair-window-development", FAMILIES, environment, lambda family: REGIMES)


def case(family, regime, draw, width):
    seed = f"repair-window:{family}:{draw}"
    switch = Random(seed).randint(*CHANGE_WINDOW)
    cutoff = switch + RECOVERY
    world = environment(family, regime, switch, f"training:{seed}")
    try:
        learned = run(world, f"learner:{seed}", TOTAL, replace(BUDGET, repair_total=width), StructuredFit)
    finally:
        world.close()
    if learned["spent"] != TOTAL or learned["blocked"]:
        raise ValueError("a repair comparison violated the interaction cap")
    bank, tickets = learned["records"], learned["tickets"]
    at_change = ticket_at(tickets, switch)
    at_cutoff = ticket_at(tickets, cutoff)
    candidate = bank.get(at_cutoff)
    post = [cycle for cycle in learned["cycles"] if "bank" in cycle and switch <= cycle["start"] < cutoff]
    finished = [cycle for cycle in post if cycle["finish"] <= cutoff]
    fresh = [cycle["finish"] - switch for cycle in finished if cycle["proof"]["bound"] > 0]
    score = SCORING.score(family, regime, seed, candidate)["value"]
    return dict(family=family, regime=regime, draw=draw, repair_window=width,
                initial=learned["initial"] is not None, live_at_change=at_change is not None,
                live_at_recovery=at_cutoff is not None, attempted=bool(post), completed=bool(finished),
                recovered_proof=bool(fresh), first_proof=min(fresh) if fresh else None,
                envelope_alarms=sum(alarm["stage"] == "envelope" and alarm["time"] <= cutoff for alarm in learned["alarms"]),
                active_clock=sum(max(0, min(ticket["end"], cutoff) - max(ticket["start"], switch))
                                 for ticket in tickets) / RECOVERY, value=score)


def develop(family, shard, output):
    rows = [case(family, regime, draw, width) for draw in DRAWS[shard::2] for regime in REGIMES for width in WINDOWS]
    output.mkdir(parents=True, exist_ok=True)
    write_csv(output / "draws.csv", rows)
    summary = []
    for regime in REGIMES:
        for width in WINDOWS:
            group = [row for row in rows if row["regime"] == regime and row["repair_window"] == width]
            times = [row["first_proof"] for row in group if row["first_proof"] is not None]
            summary.append(dict(family=family, regime=regime, repair_window=width, draws=len(group),
                                active_clock=mean(row["active_clock"] for row in group),
                                value=mean(row["value"] for row in group), proof_delay=median(times) if times else None,
                                **{field: sum(row[field] for row in group) for field in
                                   ("initial", "live_at_change", "live_at_recovery", "attempted", "completed",
                                    "recovered_proof", "envelope_alarms")}))
    write_csv(output / "repair-window.csv", summary)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--family", choices=FAMILIES, required=True)
    parser.add_argument("--shard", type=int, choices=range(2), required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    develop(args.family, args.shard, args.output)
