"""Plan through only the effects identified by checked spatial action transforms."""

import argparse
from collections import Counter, defaultdict
from pathlib import Path
from statistics import mean

import numpy as np

from confirmatory.study import write_csv
from online_study.learning import Controller, Representation
from wide_transfer.core import episode, select
from wide_transfer.envelope_audit_development import normalized_audit
from wide_transfer.envelope_learner import DeadlineController
from wide_transfer.evidence_budget import BUDGET
from wide_transfer.repair_window_development import environment as known_environment
from wide_transfer.repeated_action_panel import RepeatedActionEpisodes
from wide_transfer.spatial_goal import SpatialToken
from wide_transfer.spatial_permutation import fit_permutation
from wide_transfer.structured_fit import StructuredFit
from wide_transfer.structured_panel import StructuredEpisodes


FAMILIES = ("cube", "freeway", "babyai")
ARMS = ("structured", "observed_goal", "regularity")
DRAWS = range(893000, 893012)
DEPTH, BEAM = 7, 64


def environment(family, seed):
    constructor = {"cube": RepeatedActionEpisodes, "freeway": StructuredEpisodes, "babyai": known_environment}[family]
    return constructor(family, "stationary", 0, seed)


def view(observation):
    return observation.view[0] if isinstance(observation, SpatialToken) else None


def training_data(trials, baseline):
    folds, goals, support = [defaultdict(list), defaultdict(list)], [], set()
    shape = next((view(trial.observation).shape for trial in trials if view(trial.observation) is not None), None)
    if shape is None:
        return shape, folds, goals, support
    for i, trial in enumerate(trials):
        observation = trial.observation
        for remaining, action, result in trial.trace:
            support.add((observation, action))
            before, after = view(observation), view(result.observation)
            observation = result.observation
            if before is None or after is None or before.shape != shape or after.shape != shape:
                continue
            folds[i % 2][action].append((before.ravel(), after.ravel()))
            if result.reward > baseline:
                goals.append(after.ravel())
    return shape, folds, goals, support


def impurity(views):
    rows = (views[..., :, None] == views[..., None, :]).sum(axis=-1).max(axis=-1)
    return (views.shape[-1] - rows).sum(axis=-1)


class StructuredSearch:
    def __init__(self, models, shape, goals):
        self.models, self.shape = models, shape
        self.goals = np.asarray(goals)

    def rank(self, boards):
        if self.goals.size:
            return (boards[:, None, :] != self.goals[None, :, :]).sum(axis=-1).min(axis=1)
        images = boards.reshape(-1, *self.shape)
        return np.minimum(impurity(images), impurity(np.swapaxes(images, 1, 2)))

    def plan(self, initial, horizon):
        initial = initial.ravel()
        best, route = int(self.rank(initial[None, :])[0]), ()
        starting_key = initial.tobytes()
        visited = {starting_key}
        states, paths = initial[None, :], [()]
        for _ in range(min(DEPTH, horizon - 1)):
            successors, commands = [], []
            for action, model in self.models.items():
                next_boards, valid = model.predict(states)
                for predicted, path, accepted in zip(next_boards, paths, valid, strict=True):
                    key = predicted.tobytes()
                    if accepted and key == starting_key and best == 0:
                        return (*path, action)
                    if accepted and key not in visited:
                        visited.add(key)
                        successors.append(predicted)
                        commands.append((*path, action))
            if not successors:
                break
            matrix = np.asarray(successors)
            scores = self.rank(matrix)
            keep = np.argsort(scores, kind="stable")[:BEAM]
            if scores[keep[0]] < best:
                best, route = int(scores[keep[0]]), commands[keep[0]]
                if best == 0:
                    break
            states, paths = matrix[keep], [commands[index] for index in keep]
        return route


class SearchPolicy:
    representation = Representation()

    def __init__(self, search, horizon, fallback):
        self.search, self.horizon, self.fallback = search, horizon, fallback
        self.guards, self.table = {}, {}

    def action(self, context, remaining, abort=False):
        if remaining == self.horizon:
            self.route, self.failed, self.expected = (), False, None
        board = view(context[0])
        if abort or remaining == 1 or board is None or board.shape != self.search.shape or not self.search.models:
            return self.fallback
        if self.expected is not None and not np.array_equal(self.expected, board.ravel()):
            self.failed = True
        if self.failed:
            return self.fallback
        if not self.route:
            self.route = self.search.plan(board, remaining)
        if not self.route:
            return self.fallback
        action, *self.route = self.route
        self.expected, unique = self.search.models[action].predict(board.ravel())
        return action if unique else self.fallback


def evaluate(family, seed, policy, support):
    world = environment(family, f"evaluation:{seed}")
    values, outside, active, invalidated = [], 0, 0, 0
    try:
        horizon = world.interface.horizon
        for _ in range(32):
            trial = episode(world, world.spent + horizon + 1, policy)
            values.append(trial.returned)
            invalidated += getattr(policy.base, "failed", False)
            observation = trial.observation
            for _, action, result in trial.trace:
                if action != world.interface.fallback:
                    active += 1
                    outside += (observation, action) not in support
                observation = result.observation
    finally:
        world.close()
    return mean(values), outside / active if active else 0.0, invalidated


def case(family, draw):
    seed = f"spatial-transform:{family}:{draw}"
    world = environment(family, f"training:{seed}")
    reference = Controller(Representation(), world.interface.fallback)
    try:
        baseline = episode(world, 2, reference).returned
        fit = StructuredFit(world.interface, seed, baseline)
        fit.advance(world, BUDGET.fit, BUDGET.fit - world.spent)
        bank = {name: DeadlineController(policy) for name, policy in fit.bank().items()}
        shape, splits, goals, support = training_data(fit.trials, baseline)
        models, status = {}, Counter()
        for action in world.interface.protected:
            if action == world.interface.fallback or shape is None:
                continue
            model, reason = fit_permutation(splits[0][action], splits[1][action], int(np.prod(shape)))
            status[reason] += 1
            if model is not None:
                models[action] = model
        horizon = world.interface.horizon
    finally:
        world.close()
    for arm in ARMS:
        checking = environment(family, f"audit:{seed}")
        try:
            if arm == "structured":
                name, _ = select(checking, bank, BUDGET.screen)
                candidate = bank[name]
            elif arm == "observed_goal" and not goals:
                candidate = DeadlineController(reference)
            else:
                search = StructuredSearch(models, shape, goals if arm == "observed_goal" else ())
                candidate = DeadlineController(SearchPolicy(search, horizon, reference.fallback))
            proof = normalized_audit(checking, candidate, reference, 4096, 1, 0.0)
        finally:
            checking.close()
        certified = proof["bound"] > 0
        value, outside, invalidated = evaluate(family, seed, candidate, support)
        yield dict(draw=draw, family=family, arm=arm, goals=len(goals), maps=len(models),
                   identified=sum(model.identified for model in models.values()),
                   contradicted_fit=status["contradicted_fit"], contradicted_check=status["contradicted_check"],
                   certified=certified, outside_support=outside, value=value, invalidated=invalidated,
                   gain=(value - baseline) / (1 - baseline) if certified else 0.0)


def develop(family, shard, output):
    rows = [row for draw in DRAWS[shard::2] for row in case(family, draw)]
    output.mkdir(parents=True, exist_ok=True)
    write_csv(output / "draws.csv", rows)
    summary = []
    for arm in ARMS:
        group = [row for row in rows if row["arm"] == arm]
        summary.append(dict(family=family, arm=arm, draws=len(group), certified=sum(r["certified"] for r in group),
                            **{field: mean(row[field] for row in group) for field in
                               ("goals", "maps", "identified", "contradicted_fit", "contradicted_check", "outside_support",
                                "value", "gain", "invalidated")}))
    write_csv(output / "spatial-permutation.csv", summary)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--family", choices=FAMILIES, required=True)
    parser.add_argument("--shard", type=int, choices=range(2), required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    develop(args.family, args.shard, args.output)
