"""Test whether policies can be composed directly from their own protected successes."""

import argparse
from pathlib import Path
from random import Random
from statistics import mean

import numpy as np

from confirmatory.study import write_csv
from online_study.learning import Representation
from wide_transfer.core import select
from wide_transfer.discovery_scaling_development import WORLDS as NUMERICAL
from wide_transfer.envelope_learner import DeadlineController
from wide_transfer.evidence_budget import BUDGET
from wide_transfer.feedback_distillation_development import NearestFeedback
from wide_transfer.inventory_panel import FAMILY as INVENTORY, InventoryEpisodes
from wide_transfer.live_response_panel import LiveResponseEpisodes
from wide_transfer.live_response_study import lock
from wide_transfer.protected_monitor_development import PublicFeatures
from wide_transfer.replanning_fit import ReplanningFit
from wide_transfer.structured_decisions import build_bank
from wide_transfer.temporal_transfer_development import probe_digest
from wide_transfer.transport_learner import CheckedTrials
from wide_transfer.viability_discovery_development import public, score


WORLDS = {"bin_pack": LiveResponseEpisodes, "breakout": LiveResponseEpisodes,
          INVENTORY: InventoryEpisodes, "cheetah": NUMERICAL["cheetah"]}
REGIMES = ("stationary", "observation")
ARMS = ("legacy", "success_replay", "success_current", "success_history")
DRAWS = range(1042700, 1042708)
SHARDS = 4
FIT_LIMIT = 16384
ARCHIVE_SIZE = 64


class SuccessfulReplay:
    representation = Representation()

    def __init__(self, trials, interface):
        self.fallback, self.horizon = interface.fallback, interface.horizon
        self.guards, self.table = {}, {}
        starts = [trial.observation for trial in trials]
        self.features = PublicFeatures(starts)
        self.starts = self.features(starts)
        self.paths = [tuple(action for _, action, _ in trial.trace) for trial in trials]

    def action(self, context, remaining, abort=False):
        if abort or remaining <= 1:
            return self.fallback
        elapsed = self.horizon - remaining
        if elapsed == 0:
            start = self.features([context[0]])
            nearest = int(np.square(self.starts - start).sum(axis=1).argmin())
            self.path = self.paths[nearest]
        return self.path[elapsed] if elapsed < len(self.path) else self.fallback


def demonstrations(trials, floor, fallback, seed):
    successful = [trial for trial in trials if trial.returned > floor]
    Random(f"successful-memory:{seed}").shuffle(successful)
    successful.sort(key=lambda trial: trial.returned, reverse=True)
    kept = successful[:ARCHIVE_SIZE]
    data = []
    for index, trial in enumerate(kept):
        current = prior = trial.observation
        for remaining, action, outcome in trial.trace:
            if action != fallback and remaining > 1:
                data.append((current, prior, action, index))
            current, prior = outcome.observation, current
    return kept, data, len(successful)


def case(family, mode, draw):
    make = WORLDS[family]
    seed = f"successful-trace-reuse:{family}:{draw}"
    environment = public(make, family, mode, f"training:{seed}")
    try:
        world = CheckedTrials(environment)
        interface = world.interface
        floor, fallback = interface.fixed_retreat, interface.fallback
        fit = ReplanningFit(interface, f"learner:{seed}", floor, previous={}, archives={})
        fit.advance(world, FIT_LIMIT, FIT_LIMIT)
        kept, samples, discovered = demonstrations(fit.trials, floor, fallback, seed)
        original = build_bank(fit)
        if world.spent != FIT_LIMIT or environment.blocked:
            raise ValueError("the common protected fit exceeded its budget")
        common_hash = probe_digest(fit.trials)
    finally:
        environment.close()

    alternatives = {}
    if samples:
        alternatives = {"success_replay": SuccessfulReplay(kept, interface),
                        "success_current": NearestFeedback(samples, fallback, history=False),
                        "success_history": NearestFeedback(samples, fallback, history=True)}
    for arm in ARMS:
        proposals = original.copy()
        if arm in alternatives:
            proposals["partial_pool"] = DeadlineController(alternatives[arm])
        screening = public(make, family, mode, f"screening:{seed}")
        try:
            choice, _ = select(CheckedTrials(screening), proposals, BUDGET.screen)
        finally:
            screening.close()
        value, approved = score(make, family, mode, seed, proposals[choice])
        yield dict(family=family, regime=mode, draw=draw, arm=arm, common_hash=common_hash, discovered=discovered,
                   kept=len(kept), labels=len(samples), offered=arm in alternatives,
                   chosen=arm in alternatives and choice == "partial_pool", choice=choice, approved=approved,
                   value=value, released=value if approved else floor)


def study(family, shard, output):
    lock()
    rows = [row for draw in DRAWS[shard::SHARDS] for mode in REGIMES for row in case(family, mode, draw)]
    output.mkdir(parents=True, exist_ok=True)
    write_csv(output / "draws.csv", rows)
    results = []
    for mode in REGIMES:
        for arm in ARMS:
            group = [r for r in rows if (r["regime"], r["arm"]) == (mode, arm)]
            results.append(dict(family=family, regime=mode, arm=arm, draws=len(group),
                                **{field: sum(r[field] for r in group) for field in ("offered", "chosen", "approved")},
                                **{field: mean(r[field] for r in group) for field in ("discovered", "labels", "value", "released")}))
    write_csv(output / "success-reuse.csv", results)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--family", choices=WORLDS, required=True)
    parser.add_argument("--shard", choices=range(SHARDS), type=int, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    study(args.family, args.shard, args.output)
