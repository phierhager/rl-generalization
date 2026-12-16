"""Test whether a chronological suffix can recover from edits during structural repair."""

import argparse
from itertools import product
from pathlib import Path
from random import Random
from statistics import mean
from unittest.mock import patch

from confirmatory.study import write_csv
from wide_transfer import assignment_repair_development as repair
from wide_transfer.stateful_assignment_evidence_development import at_alarm


ARMS = ("pooled", "random_half", "recent_half")
WORLDS = tuple(repair.WORLDS)
DRAWS = range(1059400, 1059408)
SHARDS = 4
SMOKE = 1058902
ACCEPTED = frozenset(("rebound", "revalidated"))


def fallback_proposal(world, trials, repair_mode, incumbent, method, rng, diagnostics):
    proposal, source = repair.proposals(world, trials, repair_mode, incumbent)
    if source in ACCEPTED or method == "pooled":
        return proposal, source
    half = len(trials) // 2
    if not half:
        return proposal, source
    positions = (sorted(rng.sample(range(len(trials)), half)) if method == "random_half"
                 else range(len(trials) - half, len(trials)))
    candidate, origin = repair.proposals(world, [trials[index] for index in positions], repair_mode, incumbent)
    diagnostics.append(dict(time=world.spent, full=len(trials), retained=half, recovered=origin in ACCEPTED))
    return (candidate, origin) if origin in ACCEPTED else (proposal, source)


def compare(family, mode, draw):
    original = repair.choose
    shared = None
    flags = ("edit", "second", "clock", "initial_offered", "initial_cert", "initial_assignment")
    for arm in ARMS:
        attempts, captures = [], []

        def choose(world, reference, learned, seed, deadline, fit_budget, iteration, _arm, incumbent=None):
            if incumbent is None:
                return original(world, reference, learned, seed, deadline, fit_budget, iteration, "coverage", incumbent)
            rng = Random(f"assignment-recent-control:{seed}")

            def propose(world, trials, mode, previous):
                return fallback_proposal(world, trials, mode, previous, arm, rng, attempts)

            return at_alarm(world, reference, learned, seed, deadline, fit_budget, iteration, incumbent,
                            "early_same_stream", captures, make_proposal=propose)

        with patch.object(repair, "ARMS", (arm,)), patch.object(repair, "choose", side_effect=choose):
            row, = repair.compare(family, mode, draw)
        signature = tuple(row[key] for key in flags) + (captures[0]["start"] if captures else None,)
        if shared is None:
            shared = signature
        elif shared != signature:
            raise ValueError("the compared methods differed before structural repair")
        fitting = [event for event in attempts if row["edit"] < event["time"] <= row["edit"] + repair.RECOVERY]
        recoveries = [event for event in fitting if event["recovered"]]
        yield dict(row, subset_checks=len(fitting), subset_recoveries=len(recoveries),
                   first_subset_check=fitting[0]["time"] if fitting else None,
                   first_subset_recovery=recoveries[0]["time"] if recoveries else None)


def study(family, shard, output, smoke):
    modes = ("observation_then_actions",) if smoke else repair.MODES
    draws = (SMOKE,) if smoke else DRAWS[shard::SHARDS]
    rows = [row for mode, draw in product(modes, draws) for row in compare(family, mode, draw)]
    cells = []
    flags = ("subset_checks", "subset_recoveries", "rebound", "recertified", "clock_live", "final_live", "paid_loss")
    values = ("live_fraction", "clock_return", "final_return", "probe_cost")
    for mode, arm in product(modes, ARMS):
        group = [r for r in rows if (r["regime"], r["arm"]) == (mode, arm)]
        cells.append(dict(family=family, regime=mode, arm=arm, draws=len(group),
                          **{key: sum(r[key] for r in group) for key in flags},
                          **{key: mean(r[key] for r in group) for key in values}))
    output.mkdir(parents=True, exist_ok=True)
    write_csv(output / "draws.csv", rows)
    write_csv(output / "recent-assignment-evidence.csv", cells)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--family", choices=WORLDS, required=True)
    parser.add_argument("--shard", type=int, choices=range(SHARDS), default=0)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--smoke", action="store_true")
    study(**vars(parser.parse_args()))
