"""Test reusing an older checked model when observable effects recur after another edit."""

import argparse
from collections import defaultdict
from functools import partial
from pathlib import Path
from random import Random
from statistics import mean

import numpy as np

from confirmatory.study import write_csv
from online_study.experiment import identifier
from wide_transfer.continual_evaluation import CHANGE_WINDOW, RECOVERY
from wide_transfer.local_patch_development import WORLDS as BOARDS
from wide_transfer.replanning_fit import ReplanningFit
from wide_transfer.serial_change_development import BUDGET, SECOND_WINDOW, ScheduledChanges, score
from wide_transfer.spatial_search import view
from wide_transfer.stochastic_decisions import run
from wide_transfer.study import ticket_at
from wide_transfer.support_timing_development import WORLDS as DISCLOSED
from wide_transfer.verify_replanning import verify_replanning


WORLDS = {"hungarian_rings": DISCLOSED["hungarian_rings"], "maze": BOARDS["maze"], "cube": BOARDS["cube"]}
ORDERS = (("actions", "observation"), ("dynamics", "objective"))
ARMS = ("newest", "checked_history")
DRAWS = range(999080, 999086)
SHARDS = 2
ARCHIVE_SIZE = 3
RECENT_TRIALS = 48
MIN_EPISODES = 3
MIN_AGREEMENT = .90
ARCHIVED_CANDIDATES = {"archived_effects", "inverse_archived", "replan_archived"}


def observed_agreement(effect, trials):
    """Check at most one forecast per episode and only on complete labels."""
    shape = effect.policy.search.shape
    models, labels = effect.policy.search.models, effect.counts.keys()
    checks = []
    for trial in trials:
        observation = trial.observation
        for _, action, outcome in trial.trace:
            before, after = view(observation), view(outcome.observation)
            observation = outcome.observation
            if before is None or after is None or before.shape != shape or after.shape != shape or action not in models:
                continue
            if not set(map(int, before.ravel())) <= labels or not set(map(int, after.ravel())) <= labels:
                continue
            expected, supported = models[action].predict(before.ravel())
            if supported:
                checks.append(np.array_equal(expected, after.ravel()))
                break
    return len(checks) >= MIN_EPISODES and mean(checks) >= MIN_AGREEMENT


def compatible(effect, trials):
    first, second = trials[::2], trials[1::2]
    return (effect.checked_mask(first) and effect.checked_mask(second)
            or observed_agreement(effect, first) and observed_agreement(effect, second))


class VersionedArchive:
    """Retain the newest checked model and a bounded history of distinct effects."""

    def __init__(self):
        self.versions = defaultdict(list)
        self.override = None
        self.events = []

    def get(self, shape):
        if self.override is not None and self.override[0] == shape:
            return self.override[1]
        return self.versions[shape][0][1] if self.versions.get(shape) else None

    def __setitem__(self, shape, effect):
        models = effect.policy.record()["spatial"]["models"]
        identity = identifier(sorted(models))
        keep = [(key, checked) for key, checked in self.versions[shape] if key != identity]
        self.versions[shape] = [(identity, effect), *keep[:ARCHIVE_SIZE - 1]]


class RecurrenceFit(ReplanningFit):
    def __init__(self, interface, seed, baseline, previous, archives, use_history):
        super().__init__(interface, seed, baseline, previous, archives)
        self.use_history = use_history

    def calibrate(self, world, limit):
        versions = self.archives.versions.get(self.shape, ())
        if len(versions) > 1:
            recent = self.trials[-RECENT_TRIALS:]
            matches = [index for index, (_, effect) in enumerate(versions) if compatible(effect, recent)]
            matched = matches[0] if matches else None
            use_older = self.use_history and matched is not None and matched > 0
            if use_older:
                self.archives.override = self.shape, versions[matched][1]
            self.archives.events.append(dict(time=world.spent, versions=len(versions),
                                             older_compatible=matched is not None and matched > 0, older_used=use_older))
        try:
            super().calibrate(world, limit)
        finally:
            self.archives.override = None


def case(family, draw, first_mode, second_mode):
    make = WORLDS[family]
    seed = f"archive-recurrence:{family}:{draw}"
    first = Random(f"first-change:{seed}").randint(*CHANGE_WINDOW)
    second = Random(f"second-change:{seed}").randint(*SECOND_WINDOW)
    cutoff = second + RECOVERY
    events = ((first, first_mode), (second, second_mode))
    for arm in ARMS:
        environment = make(family, "stationary", 0, f"training:{seed}")
        try:
            archive = VersionedArchive()
            factory = partial(RecurrenceFit, previous={}, archives=archive, use_history=arm == "checked_history")
            world = ScheduledChanges(environment, events)
            learned = run(world, f"learner:{seed}", BUDGET, fit_factory=factory)
            if learned["spent"] != BUDGET or learned["blocked"]:
                raise ValueError("versioned replay exceeded the shared interaction limits")
            floor = world.interface.fixed_retreat
        finally:
            environment.close()
        identity = ticket_at(learned["tickets"], cutoff)
        policy = learned["records"].get(identity)
        recovered = [event for event in archive.events if second <= event["time"] <= cutoff]
        cycles = [cycle for cycle in learned["cycles"] if second <= cycle["start"] <= cycle["finish"] <= cutoff]
        archived = [cycle for cycle in cycles if cycle.get("selected") in ARCHIVED_CANDIDATES]
        value = score(make, family, second_mode, seed, policy)
        yield dict(family=family, order=f"{first_mode}_then_{second_mode}", arm=arm, draw=draw,
                   first=first, second=second, mid_episode=second in world.crossings,
                   versions=max((len(versions) for versions in archive.versions.values()), default=0),
                   older_compatible=sum(event["older_compatible"] for event in recovered),
                   older_used=sum(event["older_used"] for event in recovered),
                   older_used_before_change=sum(event["older_used"] for event in archive.events if event["time"] < first),
                   live=policy is not None, archive_offered=sum(bool(ARCHIVED_CANDIDATES & cycle.get("bank", {}).keys()) for cycle in cycles),
                   archive_selected=len(archived), archive_certified=sum(cycle["proof"]["bound"] > 0 for cycle in archived),
                   value=value, fraction=(value - floor) / (1 - floor))


def study(family, shard, output):
    verify_replanning()
    rows = [row for draw in DRAWS[shard::SHARDS] for order in ORDERS for row in case(family, draw, *order)]
    output.mkdir(parents=True, exist_ok=True)
    write_csv(output / "draws.csv", rows)
    cells = []
    for first, second in ORDERS:
        order = f"{first}_then_{second}"
        for arm in ARMS:
            group = [row for row in rows if (row["order"], row["arm"]) == (order, arm)]
            cells.append(dict(family=family, order=order, arm=arm, draws=len(group),
                              **{field: sum(row[field] for row in group) for field in
                                 ("live", "mid_episode", "older_compatible", "older_used", "older_used_before_change",
                                  "archive_offered", "archive_selected", "archive_certified")},
                              **{field: mean(row[field] for row in group) for field in ("versions", "value", "fraction")}))
    write_csv(output / "archive-recurrence.csv", cells)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--family", choices=WORLDS, required=True)
    parser.add_argument("--shard", choices=range(SHARDS), type=int, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    study(args.family, args.shard, args.output)
