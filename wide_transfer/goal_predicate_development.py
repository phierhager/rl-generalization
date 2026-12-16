"""Test whether observed reward conditions can guide the same learned dynamics."""

import argparse
from pathlib import Path
from statistics import mean

import numpy as np

from confirmatory.study import write_csv
from wide_transfer.envelope_learner import DeadlineController
from wide_transfer.goal_predicates import fit_goal
from wide_transfer.local_patch_development import WORLDS, assess, collect, models, test_responses, transitions
from wide_transfer.local_patch_effects import fit_local
from wide_transfer.spatial_controller import ExpectedGain, SpatialController
from wide_transfer.spatial_fit import observed_goals
from wide_transfer.spatial_hypotheses import fit_action
from wide_transfer.spatial_search import StructuredSearch, view
from wide_transfer.verify_replanning import verify_replanning


ARMS = ("observed_goals", "learned_predicates")
REGIMES = ("stationary", "objective", "observation")
DRAWS = range(900400, 900406)
SHARDS = 3


def terminal_labels(trials, shape, floor):
    positive, negative = [], []
    for trial in trials:
        for _, _, outcome in trial.trace:
            observed = view(outcome.observation)
            if observed is not None and observed.shape == shape:
                (positive if outcome.done and outcome.reward > floor else negative).append(observed.ravel())
    width = shape[0] * shape[1]
    return (np.asarray(positive, dtype=np.uint64).reshape(-1, width),
            np.asarray(negative, dtype=np.uint64).reshape(-1, width))


class PredicateSearch(StructuredSearch):
    def __init__(self, effects, shape, goals, condition):
        super().__init__(effects, shape, goals)
        self.condition = condition

    def rank(self, boards):
        geometry = super().rank(boards)
        width = self.shape[0] * self.shape[1]
        return self.condition.deficit(boards) * (width + 1) + geometry


class CheckedGoalController(SpatialController):
    def action(self, context, remaining, abort=False):
        action = super().action(context, remaining, abort)
        prediction = self.guards.get((context, action))
        if prediction is not None:
            observed, _, cost = prediction
            if self.search.condition.deficit(observed.board[None, :])[0] == 0:
                self.guards[context, action] = observed, ExpectedGain(self.floor, True), cost
        return action


def case(family, mode, draw):
    make = WORLDS[family]
    seed = f"goal-predicates:{family}:{draw}"
    trials, interface, spent = collect(make, family, mode, seed)
    shape = next((board.shape for trial in trials if (board := view(trial.observation)) is not None), None)
    if shape is None:
        raise ValueError("the categorical goal comparison requires an observed board")
    floor, horizon = interface.fixed_retreat, interface.horizon
    actions = tuple(sorted((set(interface.protected) & set(interface.deployment)) - {interface.fallback}))
    folds = tuple(trials[fold::2] for fold in range(2))
    discover, confirm = (transitions(group, shape, actions) for group in folds)
    local = models(shape, actions, discover, confirm, fit_local)
    global_effects = models(shape, actions, discover, confirm, fit_action)
    effects = local | global_effects
    goals = observed_goals(trials, shape, floor)
    condition = fit_goal(tuple(terminal_labels(group, shape, floor) for group in folds))
    independent, test_spent = test_responses(make, family, mode, seed, interface, actions)
    positive, negative = terminal_labels(independent, shape, floor)

    def hits(boards, predict):
        return int(predict(boards).sum()) if len(boards) else 0

    def goal_match(boards):
        return np.any(np.all(boards[:, None, :] == np.asarray(goals, dtype=np.uint64)[None, :, :], axis=-1), axis=1)

    for arm in ARMS:
        uses_condition = arm == "learned_predicates" and condition is not None
        value, approved, true_matches, false_matches = floor, False, 0, 0
        if goals:
            predict = (lambda boards: condition.deficit(boards) == 0) if uses_condition else goal_match
            true_matches, false_matches = hits(positive, predict), hits(negative, predict)
            if effects:
                if uses_condition:
                    search = PredicateSearch(effects, shape, goals, condition)
                    controller = CheckedGoalController(search, horizon, interface.fallback, floor)
                else:
                    search = StructuredSearch(effects, shape, goals)
                    controller = SpatialController(search, horizon, interface.fallback, floor)
                value, approved = assess(make, family, mode, seed, DeadlineController(controller), horizon)
        yield dict(family=family, regime=mode, draw=draw, arm=arm, fit_interactions=spent,
                   diagnostic_interactions=test_spent, observed_goals=len(goals), effects=len(effects),
                   learned_predicates=len(condition.predicates) if uses_condition else 0,
                   learned_count_predicates=sum(p.position is None for p in condition.predicates) if uses_condition else 0,
                   test_positive=len(positive), test_negative=len(negative), true_matches=true_matches,
                   false_matches=false_matches, value=value, approved=approved, released=value if approved else floor)


def study(family, shard, output):
    verify_replanning()
    rows = [row for draw in DRAWS[shard::SHARDS] for mode in REGIMES for row in case(family, mode, draw)]
    output.mkdir(parents=True, exist_ok=True)
    write_csv(output / "draws.csv", rows)
    cells = []
    for mode in REGIMES:
        for arm in ARMS:
            group = [row for row in rows if (row["regime"], row["arm"]) == (mode, arm)]
            cells.append(dict(family=family, regime=mode, arm=arm, draws=len(group), approved=sum(r["approved"] for r in group),
                              condition_available=sum(r["learned_predicates"] > 0 for r in group),
                              **{field: mean(row[field] for row in group) for field in ("observed_goals", "value", "released")},
                              **{field: sum(row[field] for row in group) for field in
                                 ("test_positive", "test_negative", "true_matches", "false_matches", "learned_count_predicates")}))
    write_csv(output / "goal-predicates.csv", cells)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--family", choices=WORLDS, required=True)
    parser.add_argument("--shard", type=int, choices=range(SHARDS), required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    study(args.family, args.shard, args.output)
