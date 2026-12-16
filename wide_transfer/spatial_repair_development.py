"""Recheck motion structure and seek fresh goal evidence after hidden changes."""

import argparse
from collections import defaultdict
from pathlib import Path
from random import Random
from statistics import mean

import numpy as np

from confirmatory.study import write_csv
from online_study.learning import Controller, Representation
from wide_transfer.core import episode
from wide_transfer.envelope_audit_development import normalized_audit
from wide_transfer.envelope_learner import DeadlineController
from wide_transfer.repeated_action_panel import RepeatedActionEpisodes
from wide_transfer.spatial_permutation import fit_permutation, perfect_matching
from wide_transfer.spatial_permutation_development import SearchPolicy, StructuredSearch, view
from wide_transfer.transform_budget_development import Pulse, learn


DRAWS = range(895000, 895016)
REGIMES = ("actions", "objective")
ARMS = ("retain_structure", "refit_structure")


class GoalGuard(SearchPolicy):
    def action(self, context, remaining, abort=False):
        if remaining == self.horizon:
            self.goal_missed = False
        elif self.expected is not None and self.search.goals.size:
            board = view(context[0])
            if board is not None and np.array_equal(self.expected, board.ravel()):
                self.goal_missed |= bool(np.any(np.all(self.search.goals == self.expected, axis=1)))
        return super().action(context, remaining, abort or self.goal_missed)


class ContextProbe(Pulse):
    def action(self, context, remaining, abort=False):
        position = self.horizon - remaining
        if abort or remaining == 1 or position > len(self.prefix):
            return self.fallback
        return self.prefix[position] if position < len(self.prefix) else self.command


def world(mode, switch, source):
    return RepeatedActionEpisodes("cube", mode, switch, source)


def program(env, structure, goals):
    search = StructuredSearch(structure.models, structure.shape, goals)
    return DeadlineController(GoalGuard(search, env.interface.horizon, env.interface.fallback))


def sample(env, policy):
    return episode(env, env.spent + env.interface.horizon + 1, policy)


def end_board(trial, baseline):
    if trial.returned > baseline:
        board = view(trial.trace[-1][2].observation)
        if board is not None:
            return board.ravel()
    return None


def probe(env, rounds, end, seed):
    controller = ContextProbe(env.interface.horizon, env.interface.fallback)
    actions = [action for action in env.interface.protected if action != env.interface.fallback]
    observations = [defaultdict(list), defaultdict(list)]
    rng = Random(seed)
    for cycle in range(rounds):
        check = cycle % 2 == 1
        if env.spent + len(actions) * (6 if check else 3) > end:
            break
        rng.shuffle(actions)
        for action in actions:
            controller.command = action
            controller.prefix = rng.choices(actions, k=rng.randint(1, 3)) if check else []
            trial = sample(env, controller)
            position = len(controller.prefix)
            if position >= len(trial.trace):
                continue
            prior = trial.trace[position - 1][2].observation if position else trial.observation
            before, after = view(prior), view(trial.trace[position][2].observation)
            if before is not None and after is not None:
                observations[cycle % 2][action].append((before.ravel(), after.ravel()))
    return observations


def transport(models, observations):
    actions = sorted(models)
    if any(len(part[action]) < 2 for part in observations for action in actions):
        return {}
    edges = np.ones((len(actions), len(actions)), dtype=bool)
    for part in observations:
        for i, action in enumerate(actions):
            for before, after in part[action]:
                for j, source in enumerate(actions):
                    expected, identified = models[source].predict(before)
                    edges[i, j] &= identified and np.array_equal(after, expected)
    match = perfect_matching(edges)
    if match is None or not match.identified:
        return {}
    return {action: models[actions[index]] for action, index in zip(actions, match.indices, strict=True)}


def discover(env, structure, goals, limit, baseline):
    known = {board.tobytes() for board in goals}
    candidates = {}
    for board in goals:
        for model in structure.models.values():
            next_board, identified = model.predict(board)
            key = next_board.tobytes()
            if identified and key not in known:
                candidates[key] = next_board
    while candidates and env.spent + env.interface.horizon + 1 <= limit:
        controller = program(env, structure, list(candidates.values()))
        trial = sample(env, controller)
        positive = end_board(trial, baseline)
        if positive is not None:
            return [positive]
        reached = {board.ravel().tobytes() for _, _, result in trial.trace
                   if (board := view(result.observation)) is not None}
        for key in candidates.keys() & reached:
            del candidates[key]
    return []


def audited_value(env, regime, seed, structure, goals, reference, limit):
    baseline = env.interface.fixed_retreat
    approved = normalized_audit(env, program(env, structure, goals), reference, limit, 1, 0.0)["bound"] > 0
    if not approved:
        return False, baseline
    checking = world(regime, 0, f"evaluation:{seed}")
    try:
        policy = program(checking, structure, goals)
        return True, mean(sample(checking, policy).returned for _ in range(32))
    finally:
        checking.close()


def case(draw, regime, arm):
    seed = f"spatial-repair:{draw}"
    _, _, _, original, _, _ = list(learn("cube", seed))[-1]
    calibration = world("stationary", 0, f"calibration:{seed}")
    try:
        baseline = calibration.interface.fixed_retreat
        reference = Controller(Representation(), calibration.interface.fallback)
        scout = program(calibration, original, ())
        successes = {}
        for _ in range(8):
            goal = end_board(sample(calibration, scout), baseline)
            if goal is not None:
                successes[goal.tobytes()] = goal
        goals = list(successes.values())
    finally:
        calibration.close()
    initial = world("stationary", 0, f"first-audit:{seed}")
    try:
        admitted = bool(goals) and normalized_audit(initial, program(initial, original, goals), reference, 4096, 1, 0.0)["bound"] > 0
    finally:
        initial.close()

    switch = Random(seed).randint(384, 767)
    env = world(regime, switch, f"release:{seed}")
    alarm, goal_missed, approved, used, repaired, value = None, False, False, 0, 0, baseline
    try:
        limit = switch + 4096
        if admitted:
            incumbent = program(env, original, goals)
            while env.spent + env.interface.horizon + 1 <= limit - 512:
                sample(env, incumbent)
                if incumbent.base.failed or incumbent.base.goal_missed:
                    alarm = env.spent
                    goal_missed = incumbent.base.goal_missed
                    break
            if alarm is None:
                approved, value = audited_value(env, regime, seed, original, goals, reference, limit)
        if alarm is not None:
            rounds = 4 if arm == "retain_structure" else 8
            evidence = probe(env, rounds, limit, f"repair-probes:{seed}")
            if arm == "retain_structure":
                models = transport(original.models, evidence)
            else:
                models = {action: model for action in original.models
                          if (model := fit_permutation(evidence[0][action], evidence[1][action], int(np.prod(original.shape)))[0]) is not None}
            used = len(models)
            structure = StructuredSearch(models, original.shape, ())
            if models:
                new_goals = discover(env, structure, goals, min(limit - 512, env.spent + 2048), baseline) if goal_missed else goals
                if new_goals:
                    approved, value = audited_value(env, regime, seed, structure, new_goals, reference, limit)
                repaired = env.spent - alarm
    finally:
        env.close()
    return dict(draw=draw, regime=regime, arm=arm, admitted=admitted, alarm=alarm is not None, goal_missed=goal_missed,
                early=alarm is not None and switch < alarm <= switch + 1024,
                models=used, interactions=repaired, approved=approved, value=value)


def develop(shard, output):
    rows = [case(draw, regime, arm) for draw in DRAWS[shard::2] for regime in REGIMES for arm in ARMS]
    output.mkdir(parents=True, exist_ok=True)
    write_csv(output / "draws.csv", rows)
    summary = []
    for regime in REGIMES:
        for arm in ARMS:
            group = [row for row in rows if row["regime"] == regime and row["arm"] == arm]
            summary.append(dict(regime=regime, arm=arm, draws=len(group),
                                **{field: sum(row[field] for row in group) for field in
                                   ("admitted", "alarm", "goal_missed", "early", "approved")},
                                **{field: mean(row[field] for row in group) for field in ("models", "interactions", "value")}))
    write_csv(output / "spatial-repair.csv", summary)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--shard", type=int, choices=range(2), required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    develop(args.shard, args.output)
