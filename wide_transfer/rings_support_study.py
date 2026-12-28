"""Measure dependence on unobserved decisions in the sealed Hungarian-rings learner."""

import argparse
from collections import defaultdict
from functools import partial
from pathlib import Path
from random import Random
from statistics import mean

from confirmatory.study import write_csv
from wide_transfer.continual_evaluation import CHANGE_WINDOW, TOTAL
from wide_transfer.core import episode
from wide_transfer.replanning_fit import ReplanningFit, restore, uses_replanning
from wide_transfer.replanning_panel import ReplanningEpisodes, regimes
from wide_transfer.replanning_study import lock
from wide_transfer.stochastic_decisions import run
from wide_transfer.top_spin_support_ablation import checkpoint


FAMILY = "hungarian_rings"
DRAWS = range(995000, 995016)
SHARDS = 4
EVALUATION_RESETS = 32
ARMS = ("released", "public_support", "native_support")


class SupportEpisodes(ReplanningEpisodes):
    def __init__(self, regime, switch, source, capture=False, allowed=None, native=False):
        super().__init__(FAMILY, regime, switch, source)
        self.capture, self.allowed, self.native = capture, allowed, native
        self.logged, self.cut = [], False

    def reset(self):
        self.public = super().reset()
        return self.public

    def step(self, action):
        clock, public, board = self.spent, int(self.public), self.task.board
        state = board if self.native else public
        if self.allowed is not None and action != self.interface.fallback and (state, action) not in self.allowed:
            self.cut = True
            action = self.interface.fallback
        issued, outcome = super().step(action)
        if self.capture and issued != self.interface.fallback:
            self.logged.append((clock, public, board, issued))
        self.public = outcome.observation
        return issued, outcome


def score(mode, seed, record, arm, allowed):
    values, cuts = [], []
    for reset in range(EVALUATION_RESETS):
        world = SupportEpisodes(mode, 0, f"score-{reset}:{seed}", allowed=allowed, native=arm == "native_support")
        try:
            horizon = world.interface.horizon
            if record is None:
                return world.baseline, 0.0
            policy = restore(record, horizon)
            values.append(episode(world, horizon + 1, policy).returned)
            cuts.append(world.cut)
        finally:
            world.close()
    return mean(values), mean(cuts)


def case(draw, mode):
    seed = f"rings-support:{draw}"
    switch = Random(f"change:{seed}").randint(*CHANGE_WINDOW)
    world = SupportEpisodes(mode, switch, f"training:{seed}", capture=True)
    try:
        fit = partial(ReplanningFit, previous={}, archives={})
        learned = run(world, f"learner:{seed}", TOTAL, fit_factory=fit)
        if learned["spent"] != TOTAL or learned["blocked"]:
            raise ValueError("a ring displacement assessment violated its interaction budget")
        key, available_at = checkpoint(learned, mode, switch)
        record = learned["records"].get(key)
        evidence = [(public, board, command) for clock, public, board, command in world.logged if clock < available_at]
    finally:
        world.close()
    rules = (None, {(public, command) for public, _, command in evidence},
             {(board, command) for _, board, command in evidence})
    for arm, allowed in zip(ARMS, rules, strict=True):
        value, cuts = score(mode, seed, record, arm, allowed)
        yield dict(family=FAMILY, regime=mode, draw=draw, arm=arm, approved=record is not None,
                   release_time=available_at, replanner=uses_replanning(record),
                   support_pairs=len(allowed) if allowed is not None else None, value=value, cut_rate=cuts)


def study(shard, output):
    lock()
    rows = [row for mode in regimes(FAMILY) for draw in DRAWS[shard::SHARDS] for row in case(draw, mode)]
    groups = defaultdict(list)
    for row in rows:
        groups[row["regime"], row["arm"]].append(row)
    output.mkdir(parents=True, exist_ok=True)
    write_csv(output / "draws.csv", rows)
    write_csv(output / "rings-support.csv", [dict(regime=mode, arm=arm, draws=len(group),
              approved=sum(r["approved"] for r in group), value=mean(r["value"] for r in group),
              cut_rate=mean(r["cut_rate"] for r in group)) for (mode, arm), group in groups.items()])


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--shard", type=int, choices=range(SHARDS), required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    study(args.shard, args.output)
