"""Compare checked local proposals and an extra incumbent slot in the same decision loop."""

import argparse
from functools import partial
from pathlib import Path
from random import Random
from statistics import mean

import numpy as np

from confirmatory.study import write_csv
from wide_transfer.continual_evaluation import CHANGE_WINDOW, RECOVERY, TOTAL
from wide_transfer.core import episode
from wide_transfer.envelope_learner import DeadlineController
from wide_transfer.evidence_budget import BUDGET
from wide_transfer.local_patch_development import MAX_BOARD_CELLS, WORLDS, models, transitions
from wide_transfer.local_patch_effects import LocalEffect, Template, fit_local
from wide_transfer.panel import REGIMES
from wide_transfer.replanning_fit import ReplanningFit, restore
from wide_transfer.spatial_controller import SpatialController
from wide_transfer.spatial_fit import observed_goals
from wide_transfer.spatial_search import StructuredSearch, view
from wide_transfer.stochastic_decisions import run
from wide_transfer.study import ticket_at
from wide_transfer.transport_learner import CheckedTrials
from wide_transfer.verify_replanning import verify_replanning


ARMS = ("sealed", "duplicate_slot", "local_proposal")
DRAWS = range(900360, 900364)
SHARDS = 2
RESETS = 24
SLOT = "checked_local_patch"


class LocalController:
    """Keep guards and search while recording the verified local update tables."""

    def __init__(self, search, horizon, fallback, floor):
        self.controller = SpatialController(search, horizon, fallback, floor)
        self.representation = self.controller.representation
        self.guards, self.table, self.fallback = self.controller.guards, self.controller.table, fallback

    def action(self, context, remaining, abort=False):
        return self.controller.action(context, remaining, abort)

    def contradiction(self, context, action, result):
        return self.controller.contradiction(context, action, result)

    def record(self):
        search = self.controller.search
        templates = [(action, [(rule.marker, rule.offsets, sorted(rule.responses.items())) for rule in effect.templates])
                     for action, effect in search.models.items()]
        return {SLOT: dict(shape=search.shape, effects=templates, goals=search.goals.tolist(), floor=self.controller.floor),
                "fallback": self.fallback, "rows": []}


def patch_policy(record):
    while record:
        if SLOT in record:
            return True
        record = record.get("deadline")
    return False


def restore_policy(record, horizon):
    if not patch_policy(record):
        return restore(record, horizon)
    if "deadline" in record:
        return DeadlineController(restore_policy(record["deadline"], horizon))
    data = record[SLOT]
    shape = tuple(data["shape"])
    effects = {action: LocalEffect(shape, tuple(Template(marker, tuple(map(tuple, offsets)),
                                                       {tuple(context): tuple(after) for context, after in mapping})
                                               for marker, offsets, mapping in rules)) for action, rules in data["effects"]}
    goals = np.asarray(data["goals"], dtype=np.uint64)
    return LocalController(StructuredSearch(effects, shape, goals), horizon, record["fallback"], data["floor"])


class PatchFit(ReplanningFit):
    def __init__(self, interface, seed, baseline, previous, archives, duplicate):
        super().__init__(interface, seed, baseline, previous, archives)
        self.duplicate = duplicate
        self.patch_source, self.patch_candidate = None, None

    def build_local(self):
        initials = [board for trial in self.trials[-12:] if (board := view(trial.observation)) is not None]
        if not initials or not 1 < initials[0].size <= MAX_BOARD_CELLS:
            return None
        shape = initials[0].shape
        goals = observed_goals(self.trials, shape, self.state.reference)
        if not goals:
            return None
        fit, check = (transitions(self.trials[fold::2], shape, self.actions) for fold in range(2))
        effects = models(shape, self.actions, fit, check, fit_local)
        if not effects:
            return None
        limit = self.state.interface
        candidate = LocalController(StructuredSearch(effects, shape, goals), limit.horizon, limit.fallback, self.state.reference)
        if any(board.shape == shape and candidate.controller.route_at(board, limit.horizon) for board in initials):
            return candidate
        return None

    def bank(self):
        choices = super().bank()
        if self.patch_source != len(self.trials):
            self.patch_source = len(self.trials)
            self.patch_candidate = self.build_local()
        if self.patch_candidate is not None:
            choices[SLOT] = choices["compact"] if self.duplicate else self.patch_candidate
        return choices


def assessment(make, family, mode, seed, record):
    source = make(family, mode, 0, f"evaluation:{seed}")
    try:
        world = CheckedTrials(source)
        floor, horizon = world.interface.fixed_retreat, world.interface.horizon
        if record is None:
            return floor
        controller = restore_policy(record, horizon)
        return mean(episode(world, world.spent + horizon + 1, controller).returned for _ in range(RESETS))
    finally:
        source.close()


def case(family, mode, draw):
    make = WORLDS[family]
    seed = f"local-loop:{family}:{draw}"
    switch = Random(f"change:{seed}").randint(*CHANGE_WINDOW)
    for arm in ARMS:
        source = make(family, mode, switch, f"training:{seed}")
        factory = (partial(ReplanningFit, previous={}, archives={}) if arm == "sealed"
                   else partial(PatchFit, previous={}, archives={}, duplicate=arm == "duplicate_slot"))
        try:
            fit = run(source, f"learner:{seed}", TOTAL, fit_factory=factory)
            if fit["spent"] != TOTAL or fit["blocked"]:
                raise ValueError("development arm exceeded the shared interaction or action budget")
        finally:
            source.close()
        cutoff = BUDGET.initial if mode == "stationary" else switch + RECOVERY
        identity = fit["initial"] if mode == "stationary" else ticket_at(fit["tickets"], cutoff)
        policy = fit["records"].get(identity)
        entries = [entry for entry in fit["cycles"] if entry["finish"] <= cutoff and SLOT in entry.get("bank", {})]
        if any(patch_policy(fit["records"][entry["bank"][SLOT]]) != (arm == "local_proposal") for entry in entries):
            raise ValueError("the proposed controller did not match its experimental arm")
        selected = [entry for entry in entries if entry["selected"] == SLOT]
        yield dict(family=family, regime=mode, draw=draw, arm=arm, live=policy is not None, local_live=patch_policy(policy),
                   slots=len(entries), selected=len(selected), positive_audits=sum(e["proof"]["bound"] > 0 for e in selected),
                   value=assessment(make, family, mode, seed, policy))


def study(family, shard, output):
    verify_replanning()
    rows = [row for draw in DRAWS[shard::SHARDS] for mode in REGIMES for row in case(family, mode, draw)]
    output.mkdir(parents=True, exist_ok=True)
    write_csv(output / "draws.csv", rows)
    cells = []
    for mode in REGIMES:
        for arm in ARMS:
            group = [row for row in rows if (row["regime"], row["arm"]) == (mode, arm)]
            cells.append(dict(family=family, regime=mode, arm=arm, draws=len(group), value=mean(r["value"] for r in group),
                              **{field: sum(row[field] for row in group) for field in
                                 ("slots", "selected", "positive_audits", "live", "local_live")}))
    write_csv(output / "local-patch-cycle.csv", cells)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--family", choices=WORLDS, required=True)
    parser.add_argument("--shard", type=int, choices=range(SHARDS), required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    study(args.family, args.shard, args.output)
