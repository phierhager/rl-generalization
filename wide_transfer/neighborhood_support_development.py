"""Measure unfamiliar decisions with an independently checked neighborhood cutoff."""

import argparse
from itertools import product
from pathlib import Path
from random import Random
from statistics import mean

import numpy as np
from scipy.spatial import cKDTree

from confirmatory.study import write_csv
from wide_transfer.certified_feedback_panel import FAMILIES, FeedbackEpisodes
from wide_transfer.certified_feedback_study import lock
from wide_transfer.certified_marker_memory import MarkerMemoryFit, restore
from wide_transfer.continual_evaluation import CHANGE_WINDOW, TOTAL
from wide_transfer.evidence_budget import BUDGET
from wide_transfer.external_support_development import (ARMS, ASSESSMENT_RESETS, CALIBRATION_RESETS, REFERENCES, SHARDS,
                                                       paths)
from wide_transfer.live_success_memory_development import with_memory
from wide_transfer.panel import REGIMES
from wide_transfer.protected_monitor_development import PublicFeatures
from wide_transfer.support_timing_development import RecordPairs
from wide_transfer.top_spin_support_ablation import checkpoint


FAMILIES_TO_TEST = tuple(name for name, spec in FAMILIES.items() if spec.qualified)
DRAWS = range(1047900, 1047908)
PROJECTION_DIMENSIONS = 16
PROJECTION_EXAMPLES = 2048
MIN_EPISODES = 16
QUANTILE = 0.95


class InitialReadouts(RecordPairs):
    def __init__(self, world):
        super().__init__(world)
        self.episode = -1

    @property
    def task(self):
        return self.world.task

    def reset(self):
        self.episode += 1
        return super().reset()

    def step(self, action):
        before = self.spent
        executed, outcome = self.world.step(action)
        if before < BUDGET.fit and executed != self.interface.fallback:
            self.history.append((self.episode, self.observation, executed))
        self.observation = outcome.observation
        return executed, outcome


class Neighborhoods:
    def __init__(self, training, seed):
        _, observations, actions = zip(*training, strict=True)
        self.features = PublicFeatures(observations)
        rows = self.features(observations)
        indices = Random(f"projection:{seed}").sample(range(len(rows)), min(PROJECTION_EXAMPLES, len(rows)))
        basis = rows[indices]
        self.center = basis.mean(axis=0)
        _, singular, components = np.linalg.svd(basis - self.center, full_matrices=False)
        keep = min(PROJECTION_DIMENSIONS, int((singular > 1e-9).sum()))
        self.components = components[:keep].T
        points = self.project(rows)
        actions = np.asarray(actions)
        self.total = cKDTree(points)
        self.per_action = {action: cKDTree(points[actions == action]) for action in sorted(set(actions))}

    def project(self, rows):
        centered = rows - self.center
        coordinates = centered @ self.components
        residual = np.sqrt(np.maximum(0.0, np.square(centered).sum(axis=1) - np.square(coordinates).sum(axis=1)))
        return np.column_stack((coordinates, residual))

    def distances(self, observations, actions):
        points = self.project(self.features(observations))
        any_distance = self.total.query(points)[0]
        matching = np.full(len(points), np.inf)
        actions = np.asarray(actions)
        for action, tree in self.per_action.items():
            chosen = actions == action
            if chosen.any():
                matching[chosen] = tree.query(points[chosen])[0]
        return any_distance, np.maximum(0.0, matching - any_distance)

    def calibrate(self, validation):
        ids, observations, actions = zip(*validation, strict=True)
        state_distance, excess = self.distances(observations, actions)
        episodes = np.asarray(ids)
        states, commands = [], []
        for identity in sorted(set(ids)):
            chosen = episodes == identity
            states.append(state_distance[chosen].max())
            supported = chosen & np.isfinite(excess)
            if supported.any():
                commands.append(excess[supported].max())
        if min(len(states), len(commands)) < MIN_EPISODES:
            return None
        return tuple(float(np.quantile(values, QUANTILE, method="higher")) for values in (states, commands))


def decisions(trial, fallback):
    now = trial.observation
    for _, action, result in trial.trace:
        if action == fallback:
            break
        yield now, action
        now = result.observation


def measure(trials, fallback, metric, limits):
    steps = [list(decisions(trial, fallback)) for trial in trials]
    flat = [decision for path in steps for decision in path]
    kinds = np.zeros(len(flat), dtype=np.int8)
    if limits is not None and flat:
        observations, actions = zip(*flat, strict=True)
        state, excess = metric.distances(observations, actions)
        kinds = np.where(state > limits[0], 1, np.where(excess > limits[1], 2, 0))
    cursor = 0
    for path in steps:
        observed = kinds[cursor:cursor + len(path)]
        first, counts = [], []
        for departure in (observed != 0, observed == 1, observed == 2):
            hits = np.flatnonzero(departure)
            first.append(int(hits[0]) if len(hits) else None)
            counts.append(len(hits))
        yield first, counts, len(path)
        cursor += len(path)


def case(family, mode, draw):
    seed = f"neighborhood-support:{family}:{draw}"
    switch = Random(f"change:{seed}").randint(*CHANGE_WINDOW)
    source = FeedbackEpisodes(family, mode, switch, f"training:{seed}")
    try:
        recorded = InitialReadouts(source)
        learned = with_memory(recorded, f"learner:{seed}", TOTAL, MarkerMemoryFit, restore)
        if learned["spent"] != TOTAL or learned["blocked"]:
            raise ValueError("the frozen policy exceeded its registered interaction or action limits")
        key, _ = checkpoint(learned, mode, switch)
        floor, fallback = source.interface.fixed_retreat, source.interface.fallback
        training = [row for row in recorded.history if row[0] % 2 == 0]
        test = [row for row in recorded.history if row[0] % 2]
    finally:
        source.close()

    base = dict(family=family, regime=mode, draw=draw, released=key is not None, reference_samples=len(training),
                calibration_samples=len(test), state_cutoff=None, excess_cutoff=None)
    if key is None:
        for arm in ARMS:
            yield dict(base, arm=arm, value=floor, crossings=0, decisions=0, missing=0, calibrated=False)
        return
    metric = Neighborhoods(training, seed) if training and test else None
    limits = metric.calibrate(test) if metric is not None else None
    if limits is not None:
        base.update(state_cutoff=limits[0], excess_cutoff=limits[1])
    record = learned["records"][key]
    proposed = paths(FeedbackEpisodes, family, mode, f"calibration:{seed}", record, True, CALIBRATION_RESETS)
    clocks = list(zip(*(row[0] for row in measure(proposed, fallback, metric, limits)), strict=True))
    actual = paths(FeedbackEpisodes, family, mode, f"assessment:{seed}", record, True, ASSESSMENT_RESETS)
    measures = list(measure(actual, fallback, metric, limits))
    count = sum(length for _, _, length in measures)
    mass = [sum(counts[i] for _, counts, _ in measures) for i in range(len(REFERENCES))]
    base.update(decisions=count, calibrated=limits is not None)
    yield dict(base, arm="released", value=mean(trial.returned for trial in actual), crossings=0, missing=mass[0])
    rng = Random(f"retreat:{seed}")
    for index, reference in enumerate(REFERENCES):
        triggered = [first[index] for first, _, _ in measures]
        independent = [rng.choice(clocks[index]) for _ in actual]
        for arm, schedule in ((reference, triggered), (f"clock_{reference}", independent)):
            stops = [age is not None and age < length for age, (_, _, length) in zip(schedule, measures, strict=True)]
            values = [floor if stop else trial.returned for stop, trial in zip(stops, actual, strict=True)]
            yield dict(base, arm=arm, value=mean(values), crossings=sum(stops), missing=mass[index])


def study(family, shard, output):
    lock()
    rows = [r for draw, mode in product(DRAWS[shard::SHARDS], REGIMES) for r in case(family, mode, draw)]
    output.mkdir(parents=True, exist_ok=True)
    write_csv(output / "draws.csv", rows)
    cells = []
    for mode, arm in product(REGIMES, ARMS):
        group = [r for r in rows if (r["regime"], r["arm"]) == (mode, arm)]
        cells.append(dict(family=family, regime=mode, arm=arm, draws=len(group), value=mean(r["value"] for r in group),
                          **{key: sum(r[key] for r in group) for key in ("released", "calibrated", "crossings", "decisions", "missing")}))
    write_csv(output / "neighborhood-support.csv", cells)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--family", choices=FAMILIES_TO_TEST, required=True)
    parser.add_argument("--shard", choices=range(SHARDS), type=int, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    study(args.family, args.shard, args.output)
