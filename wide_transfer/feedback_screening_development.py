"""Separate screening dilution from gains due to a new feedback proposal."""

import argparse
from pathlib import Path
from statistics import mean

from confirmatory.study import write_csv
from wide_transfer.certified_marker_memory import MarkerMemoryFit
from wide_transfer.core import select
from wide_transfer.evidence_budget import BUDGET
from wide_transfer.live_response_study import lock
from wide_transfer.live_success_memory_development import WORLDS
from wide_transfer.structured_decisions import build_bank, paired_improvement
from wide_transfer.temporal_transfer_development import probe_digest
from wide_transfer.transport_learner import CheckedTrials
from wide_transfer.viability_discovery_development import public, score


REGIMES = ("stationary", "observation", "actions")
ARMS = ("legacy", "duplicate_slot", "joint_screen", "paired_challenge")
DRAWS = range(1042870, 1042878)
SHARDS = 4
FIT_LIMIT = 16384
SCREEN_LIMIT = 2 * BUDGET.screen
MEMORY = "memory_proposal"


def case(family, mode, draw):
    make = WORLDS[family]
    seed = f"incremental-feedback-screening:{family}:{draw}"
    source = public(make, family, mode, f"training:{seed}")
    try:
        world = CheckedTrials(source)
        floor = world.interface.fixed_retreat
        fit = MarkerMemoryFit(world.interface, f"learner:{seed}", floor, previous={}, archives={})
        fit.advance(world, FIT_LIMIT, FIT_LIMIT)
        main = build_bank(fit)
        positional = main.pop("marker_feedback", None)
        raw = main.pop("success_memory", None)
        addition = positional if positional is not None else raw
        digest = probe_digest(fit.trials)
        if source.blocked or world.spent != FIT_LIMIT:
            raise ValueError("the common feedback fit exceeded its budget")
    finally:
        source.close()

    for arm in ARMS:
        candidates = main.copy()
        offered = addition is not None and arm in ("joint_screen", "paired_challenge")
        if arm == "duplicate_slot":
            candidates["duplicate"] = main["compact"]
        if arm == "joint_screen" and offered:
            candidates[MEMORY] = addition
        screen = public(make, family, mode, f"screen:{seed}")
        try:
            world = CheckedTrials(screen)
            limit = BUDGET.screen if arm == "paired_challenge" and offered else SCREEN_LIMIT
            selected, forecasts = select(world, candidates, limit)
            candidate = candidates[selected]
            bound = 0.0
            point = mean(forecasts[selected]) if forecasts[selected] else None
            if arm == "paired_challenge" and offered:
                bound = paired_improvement(world, addition, candidate, SCREEN_LIMIT, 1)
                if bound > 0:
                    selected, candidate, point = MEMORY, addition, None
            used = world.spent
            if screen.blocked or used > SCREEN_LIMIT:
                raise ValueError("screening exceeded its protected interaction or action limit")
        finally:
            screen.close()
        value, approved = score(make, family, mode, seed, candidate)
        yield dict(family=family, regime=mode, draw=draw, arm=arm, common_hash=digest,
                   feedback_available=addition is not None, offered=offered, chosen=selected == MEMORY,
                   choice=selected, screening_steps=used, paired_bound=bound, predicted=point,
                   optimism=point - value if point is not None else None, value=value, approved=approved,
                   released=value if approved else floor)


def study(family, shard, output):
    lock()
    rows = [row for draw in DRAWS[shard::SHARDS] for mode in REGIMES for row in case(family, mode, draw)]
    output.mkdir(parents=True, exist_ok=True)
    write_csv(output / "draws.csv", rows)
    cells = []
    for mode in REGIMES:
        for arm in ARMS:
            group = [r for r in rows if (r["regime"], r["arm"]) == (mode, arm)]
            cells.append(dict(family=family, regime=mode, arm=arm, draws=len(group),
                              **{key:sum(r[key] for r in group) for key in
                                 ("feedback_available", "offered", "chosen", "approved")},
                              **{key:mean(data) if (data := [r[key] for r in group if r[key] is not None]) else None for key in
                                 ("screening_steps", "paired_bound", "value", "released", "optimism")}))
    write_csv(output / "feedback-screening.csv", cells)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--family", choices=WORLDS, required=True)
    parser.add_argument("--shard", choices=range(SHARDS), type=int, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    study(args.family, args.shard, args.output)
