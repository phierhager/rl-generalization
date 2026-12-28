"""Measure how much a frozen policy relies on exact pairs absent at release."""

import argparse
from functools import partial
from pathlib import Path
from random import Random
from statistics import mean

from confirmatory.study import write_csv
from wide_transfer.archive_companion import PANEL, lock
from wide_transfer.archive_companion_panel import FAMILY, TopSpinEpisodes, regimes
from wide_transfer.archived_fit import ArchivedFit
from wide_transfer.continual_evaluation import CHANGE_WINDOW, RECOVERY, TOTAL
from wide_transfer.core import episode
from wide_transfer.evidence_budget import BUDGET
from wide_transfer.latent_board import restore
from wide_transfer.stochastic_decisions import run
from wide_transfer.top_spin_support_development import RecordedEpisodes


ARMS = ("released", "public_support", "native_support")
DRAWS = range(979000, 979008)
SHARDS = 4
EVALUATION_RESETS = 32


class RestrictedEpisodes(TopSpinEpisodes):
    def __init__(self, mode, source, support, native):
        super().__init__(FAMILY, mode, 0, source)
        self.support, self.native = support, native
        self.cut = False

    def reset(self):
        self.observed = super().reset()
        return self.observed

    def step(self, action):
        if self.support is not None and action != self.interface.fallback:
            state = self.task.board if self.native else int(self.observed)
            if (state, action) not in self.support:
                self.cut = True
                action = self.interface.fallback
        issued, outcome = super().step(action)
        self.observed = outcome.observation
        return issued, outcome


def checkpoint(learned, mode, edit):
    if mode == "stationary":
        key = learned["initial"]
        fits = [cycle["finish"] for cycle in learned["cycles"] if key is not None and cycle["policy"] == key
                and cycle["finish"] <= BUDGET.initial and cycle["proof"]["bound"] > 0]
        if key is not None and not fits:
            raise ValueError("the initial controller has no checked release time")
        return key, max(fits, default=0)
    cutoff = edit + RECOVERY
    for ticket in learned["tickets"]:
        if ticket["start"] <= cutoff < ticket["end"]:
            return ticket["policy"], ticket["start"]
    return None, 0


def assess(mode, seed, record, arm, support):
    baseline = PANEL.families[FAMILY].baseline
    if record is None:
        return baseline, 0.0
    values, cuts = [], []
    for reset in range(EVALUATION_RESETS):
        source = f"support-evaluation:{seed}:{reset}"
        world = RestrictedEpisodes(mode, source, support, arm == "native_support")
        try:
            horizon = world.interface.horizon
            policy = restore(record, horizon)
            values.append(episode(world, horizon + 1, policy).returned)
            cuts.append(world.cut)
        finally:
            world.close()
    return mean(values), mean(cuts)


def case(mode, draw):
    seed = f"{PANEL.namespace}:support-ablation:{FAMILY}:{draw}"
    edit = Random(f"change:{seed}").randint(*CHANGE_WINDOW)
    world = RecordedEpisodes(mode, edit, f"training:{seed}")
    try:
        factory = partial(ArchivedFit, previous={}, archives={})
        learned = run(world, f"learner:{seed}", TOTAL, fit_factory=factory)
        if learned["spent"] != TOTAL or learned["blocked"]:
            raise ValueError("the support ablation violated the registered interaction or action limits")
        key, start = checkpoint(learned, mode, edit)
        fallback = world.interface.fallback
        observed = [(public, native, command) for clock, public, native, command in world.trace
                    if clock < start and command != fallback]
    finally:
        world.close()
    supports = (None, {(public, command) for public, _, command in observed},
                {(native, command) for _, native, command in observed})
    record = learned["records"].get(key)
    for arm, support in zip(ARMS, supports, strict=True):
        value, cuts = assess(mode, seed, record, arm, support)
        yield dict(family=FAMILY, regime=mode, draw=draw, arm=arm, released=record is not None,
                   release_time=start, logged_pairs=len(support) if support is not None else None,
                   value=value, retreat_on_unsupported=cuts)


def develop(shard, output):
    lock()
    rows = [row for mode in regimes(FAMILY) for draw in DRAWS[shard::SHARDS] for row in case(mode, draw)]
    output.mkdir(parents=True, exist_ok=True)
    write_csv(output / "draws.csv", rows)
    summary = []
    for mode in regimes(FAMILY):
        for arm in ARMS:
            selected = [row for row in rows if row["regime"] == mode and row["arm"] == arm]
            summary.append(dict(regime=mode, arm=arm, draws=len(selected), released=sum(row["released"] for row in selected),
                                value=mean(row["value"] for row in selected),
                                retreat_on_unsupported=mean(row["retreat_on_unsupported"] for row in selected)))
    write_csv(output / "support-ablation.csv", summary)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--shard", type=int, choices=range(SHARDS), required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    develop(args.shard, args.output)
