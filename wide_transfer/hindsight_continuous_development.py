"""Relabel witnessed action blocks by their future public observations."""

import argparse
from pathlib import Path
from statistics import mean

import numpy as np
from scipy.spatial import cKDTree

from confirmatory.study import write_csv
from online_study.learning import Representation
from wide_transfer.continuation_development import CheckedContinuation, ContinuationBank, protected_data, scales
from wide_transfer.core import episode
from wide_transfer.envelope_learner import DeadlineController
from wide_transfer.program_bank_development import ResetChoice, WORLDS, checked
from wide_transfer.program_direction_development import estimate_metric


ARMS = ("checked_continuation", "successful_hindsight", "all_hindsight")
DRAWS = range(900140, 900148)
SHARDS = 2
DURATIONS = (8, 16, 32, 64)
EXECUTE = 4
RESETS = 32


class GoalAdvice:
    @staticmethod
    def terminal_metric(histories, rewards, floor, scale):
        metric, _ = estimate_metric(histories, rewards, floor, scale)
        return metric

    def __init__(self, paths, observed, rewards, floor, scale, successful_only):
        self.scale = scale
        positives = np.flatnonzero(rewards > floor)
        self.goals = np.asarray([observed[index][-1] for index in positives]).reshape(-1, len(scale)) / scale
        self.advice = {}
        if not len(positives):
            return
        metric = self.terminal_metric(observed, rewards, floor, scale)
        if metric is None:
            self.effects = np.eye(len(scale))
        else:
            weights, vectors = np.linalg.eigh(metric)
            self.effects = (vectors * np.sqrt(weights)) @ vectors.T
        for duration in DURATIONS:
            contexts, actions, folds = [], [], []
            for index, (program, history) in enumerate(zip(paths, observed, strict=True)):
                if successful_only and rewards[index] <= floor:
                    continue
                states = history / scale
                for start in range(0, len(states) - duration, EXECUTE):
                    origin, destination = states[start], states[start + duration]
                    contexts.append(self.context(origin, destination))
                    actions.append(program[start:start + EXECUTE])
                    folds.append(index % 2)
            self.add(duration, contexts, actions, folds)

    def context(self, current, future):
        return np.concatenate((np.broadcast_to(current, future.shape), (future - current) @ self.effects), axis=-1)

    def add(self, duration, contexts, actions, folds):
        values, groups = np.asarray(contexts), np.asarray(folds)
        if len(set(folds)) < 2:
            return
        held_back = [cKDTree(values[groups != fold]).query(values[groups == fold])[0] for fold in (0, 1)]
        radius = max(0.05, float(np.quantile(np.concatenate(held_back), 0.90)))
        self.advice[duration] = cKDTree(values), actions, radius

    def choose(self, observation, remaining):
        queries = self.context(observation / self.scale, self.goals)
        selected, nearest = (), 1.0
        for duration, (tree, actions, radius) in self.advice.items():
            if duration >= remaining:
                continue
            distances, indices = tree.query(queries)
            index = distances.argmin()
            mismatch = distances[index] / radius
            if mismatch <= nearest:
                selected, nearest = actions[indices[index]], mismatch
        return selected


class AdviceControl:
    representation = Representation()

    def __init__(self, world, advice):
        self.world, self.advice = world, advice
        self.horizon, self.fallback = world.interface.horizon, world.interface.fallback
        self.guards, self.table = {}, {}

    def action(self, context, remaining, abort=False):
        if abort or remaining <= 1:
            return self.fallback
        if remaining == self.horizon:
            self.commands, self.queries, self.uncovered = [], 0, 0
        if not self.commands:
            self.commands = list(self.advice.choose(self.world.current, remaining))
            self.queries += 1
        if not self.commands:
            self.uncovered += 1
            return self.fallback
        return int(self.commands.pop(0))


def case(family, draw, advice_type=GoalAdvice):
    make = WORLDS[family]
    seed = f"hindsight-continuous:{family}:{draw}"
    training = make(family, f"training:{seed}", capture=True)
    try:
        floor = training.interface.fixed_retreat
        paths, starts, rewards, demonstrations, seen = protected_data(training, seed)
        scale = scales(seen)
        observed = tuple(np.asarray(readout) for readout in training.logs.values())
        continuations = ContinuationBank(demonstrations, scale)
        banks = {arm: advice_type(paths, observed, rewards, floor, scale, arm == "successful_hindsight") for arm in ARMS[1:]}
        fit_steps = training.spent
    finally:
        training.close()
    positives = np.flatnonzero(rewards > floor)
    start_scale = scales(starts)

    def candidate(world, arm):
        if arm in banks and banks[arm].advice:
            return DeadlineController(AdviceControl(world, banks[arm]))
        if continuations.radius is not None:
            return DeadlineController(CheckedContinuation(world, continuations))
        return DeadlineController(ResetChoice(world, paths, starts, positives, start_scale))

    for arm in ARMS:
        test = make(family, f"checking:{seed}")
        try:
            approved = checked(test, candidate(test, arm))
        finally:
            test.close()
        world = make(family, f"evaluation:{seed}")
        try:
            policy = candidate(world, arm)
            cap = world.interface.horizon + 1
            values, queries, uncovered = [], 0, 0
            for _ in range(RESETS):
                values.append(episode(world, world.spent + cap, policy).returned)
                queries += getattr(policy.base, "queries", 0)
                uncovered += getattr(policy.base, "uncovered", 0)
        finally:
            world.close()
        value = mean(values)
        yield dict(family=family, draw=draw, arm=arm, fit_steps=fit_steps, successful_trials=len(positives), approved=approved,
                   value=value, released=value if approved else floor, queries=queries, uncovered=uncovered)


def develop(family, shard, output):
    rows = [row for draw in DRAWS[shard::SHARDS] for row in case(family, draw)]
    output.mkdir(parents=True, exist_ok=True)
    write_csv(output / "draws.csv", rows)
    cells = []
    for arm in ARMS:
        group = [row for row in rows if row["arm"] == arm]
        cells.append(dict(family=family, arm=arm, draws=len(group), approved=sum(row["approved"] for row in group),
                          **{field: mean(row[field] for row in group) for field in
                             ("successful_trials", "value", "released", "queries", "uncovered")}))
    write_csv(output / "hindsight-continuous.csv", cells)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--family", choices=WORLDS, required=True)
    parser.add_argument("--shard", type=int, choices=range(SHARDS), required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    develop(args.family, args.shard, args.output)
