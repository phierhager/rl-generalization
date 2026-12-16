"""Measure when a frozen protected explorer first encounters a sparse reward."""

import argparse
from pathlib import Path
from statistics import mean

from confirmatory.study import write_csv
from wide_transfer.archived_panel import ArchiveEpisodes
from wide_transfer.core import select
from wide_transfer.evidence_budget import BUDGET
from wide_transfer.public_readout_development import assess
from wide_transfer.replanning_fit import ReplanningFit
from wide_transfer.structured_decisions import build_bank
from wide_transfer.temporal_transfer_development import probe_digest
from wide_transfer.termination_proxy_development import LANDER, WORLDS as PREVIOUS
from wide_transfer.transport_learner import CheckedTrials
from wide_transfer.verify_archive import verify_archive
from wide_transfer.verify_replanning import verify_replanning


WORLDS = {name: PREVIOUS[name] for name in (LANDER, "ball_in_cup", "reacher")}
WORLDS["cheetah"] = ArchiveEpisodes
ARMS = ("continued", "independent_restarts")
REGIMES = ("stationary", "observation")
DRAWS = range(900700, 900708)
SHARDS = 4
BLOCKS = 8
REPORT_AT = (8192, 16384, 32768, 65536)


def case(family, regime, draw):
    make = WORLDS[family]
    seed = f"budget-discovery:{family}:{draw}"
    shared = None
    for arm in ARMS:
        environment = make(family, regime, 0, f"training:{seed}")
        try:
            world = CheckedTrials(environment)
            floor, fallback = world.interface.fixed_retreat, world.interface.fallback
            fit, first_reward, bank, trajectories = None, None, None, 0
            for block in range(BLOCKS):
                if fit is None or arm == "independent_restarts":
                    fit = ReplanningFit(world.interface, f"learner:{seed}:{block}", floor, previous={}, archives={})
                start = len(fit.trials)
                fit.advance(world, (block + 1) * BUDGET.fit, BUDGET.fit)
                trials = fit.trials[start:]
                trajectories += len(trials)
                if block == 0:
                    current = probe_digest(trials)
                    shared = shared or current
                    if current != shared:
                        raise ValueError("the continued and restart explorers had different initial experience")
                positive = [trial for trial in trials if trial.returned > floor and trial.trace[-1][1] != fallback]
                if positive:
                    first = positive[0]
                    first_reward = first.start + len(first.trace) + 1
                    bank = build_bank(fit)
                    break
            if environment.blocked or world.spent != (block + 1) * BUDGET.fit:
                raise ValueError("the explorer failed its allocated action or interaction budget")
            spent = world.spent
        finally:
            environment.close()

        approved, released = False, floor
        if bank is not None:
            screening = make(family, regime, 0, f"screening:{seed}")
            try:
                chosen, _ = select(CheckedTrials(screening), bank, BUDGET.screen)
            finally:
                screening.close()
            value, _, approved, _ = assess(make, family, regime, seed, bank[chosen])
            released = value if approved else floor
        yield dict(family=family, regime=regime, draw=draw, arm=arm, first_reward=first_reward, spent=spent,
                   common_hash=shared, trajectories=trajectories, approved=approved, released=released)


def study(family, shard, output):
    verify_replanning()
    verify_archive()
    rows = [row for draw in DRAWS[shard::SHARDS] for regime in REGIMES for row in case(family, regime, draw)]
    output.mkdir(parents=True, exist_ok=True)
    write_csv(output / "draws.csv", rows)
    cells = []
    for regime in REGIMES:
        for arm in ARMS:
            group = [r for r in rows if (r["regime"], r["arm"]) == (regime, arm)]
            cells.append(dict(family=family, regime=regime, arm=arm, draws=len(group),
                              **{f"discoveries_{limit}": sum(r["first_reward"] is not None and r["first_reward"] <= limit
                                                             for r in group) for limit in REPORT_AT},
                              approved=sum(r["approved"] for r in group), released=mean(r["released"] for r in group),
                              explored_steps=mean(r["spent"] for r in group), trajectories=mean(r["trajectories"] for r in group)))
    write_csv(output / "discovery-scaling.csv", cells)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--family", choices=WORLDS, required=True)
    parser.add_argument("--shard", choices=range(SHARDS), type=int, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    study(args.family, args.shard, args.output)
