"""Compare exact, modal, and response-set composition on disclosed native tasks."""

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
from wide_transfer.spatial_controller import ExpectedBoard, SpatialController, UnusedCost
from wide_transfer.spatial_fit import ContextPulse, observed_goals
from wide_transfer.spatial_hypotheses import fit_action
from wide_transfer.spatial_search import StructuredSearch, view
from wide_transfer.stochastic_effects import checked_responses
from wide_transfer.structured_panel import StructuredEpisodes


MODES = {"cube": ("stationary", "dynamics", "observation"), "freeway": ("stationary",)}
ARMS = ("exact", "modal", "response_set")
DRAWS = range(897000, 897012)
FIT_BUDGET = 8192


class ExpectedResponses:
    def __init__(self, boards, shape):
        self.boards = tuple(ExpectedBoard(board, shape) for board in boards)

    def __eq__(self, observation):
        return any(board == observation for board in self.boards)


class ResponseSignature:
    def __init__(self, boards, shape, goals, floor):
        self.possible = ExpectedResponses(boards, shape)
        self.goals = ExpectedResponses(goals, shape)
        self.floor = floor

    def __eq__(self, signature):
        observation, reward, _ = signature
        return self.possible == observation and (self.goals != observation or reward > self.floor)

    def __getitem__(self, column):
        return (self.possible, None, UnusedCost())[column]


class ResponsePolicy(SpatialController):
    def __init__(self, search, horizon, fallback, floor):
        super().__init__(search, horizon, fallback, floor)
        self.nominal, self.replanned = None, 0

    def action(self, context, remaining, abort=False):
        if remaining == self.horizon:
            self.nominal, self.replanned = None, 0
        if self.nominal is not None and not abort and self.nominal != context[0]:
            self.replanned += 1
            self.route = ()
        action = super().action(context, remaining, abort)
        if action != self.fallback:
            self.nominal = self.guards[context, action][0]
            outcomes = self.search.models[action].successors(view(context[0]).ravel())
            self.guards[context, action] = ResponseSignature(outcomes, self.search.shape, self.search.goals, self.floor)
        return action


def known(family, regime, seed):
    factory = RepeatedActionEpisodes if family == "cube" else StructuredEpisodes
    return factory(family, regime, 0, seed)


def probe(world, seed):
    rng = Random(f"response-sets:{seed}")
    interface = world.interface
    actions = tuple(action for action in interface.protected if action != interface.fallback)
    evidence, trials, shape = [defaultdict(list) for _ in range(3)], [], None
    for cycle in range(FIT_BUDGET):
        order = list(actions)
        rng.shuffle(order)
        for action in order:
            prefix = rng.choices(actions, k=rng.randint(1, 3)) if cycle // 3 % 2 else []
            if world.spent + len(prefix) + 3 > FIT_BUDGET:
                return evidence, trials, shape, actions
            command = ContextPulse((*prefix, action), interface.horizon, interface.fallback)
            trial = episode(world, FIT_BUDGET, command)
            trials.append(trial)
            step = len(prefix)
            if step >= len(trial.trace):
                continue
            prior = trial.trace[step - 1][2].observation if step else trial.observation
            before, after = view(prior), view(trial.trace[step][2].observation)
            if before is not None and after is not None and before.shape == after.shape:
                shape = before.shape
                evidence[cycle % 3][action].append((before.ravel(), after.ravel()))
    return evidence, trials, shape, actions


def policy(world, arm, models, shape, goals):
    controller = ResponsePolicy if arm == "response_set" else SpatialController
    return DeadlineController(controller(StructuredSearch(models, shape, goals), world.interface.horizon,
                                         world.interface.fallback, world.interface.fixed_retreat))


def result(family, regime, seed, mode, models, shape, goals):
    release = known(family, regime, f"audit:{seed}")
    score = known(family, regime, f"score:{seed}")
    try:
        baseline = release.interface.fixed_retreat
        reference = Controller(Representation(), release.interface.fallback)
        eligible = bool(models)
        proof = normalized_audit(release, policy(release, mode, models, shape, goals), reference, 4096, 1, 0.0) if eligible else None
        tested = policy(score, mode, models, shape, goals)
        values, alarms, replanned = [], 0, 0
        for _ in range(32):
            trial = episode(score, score.spent + score.interface.horizon + 1, tested)
            values.append(trial.returned)
            alarms += trial.alarm is not None
            replanned += getattr(tested.base, "replanned", 0)
        approved = bool(proof and proof["bound"] > 0)
    finally:
        release.close()
        score.close()
    value = mean(values)
    return dict(models=len(models), admitted=approved, proposal=value, value=value if approved else baseline,
                alarms=alarms, replans=replanned, audit_cost=release.spent)


def case(family, regime, draw):
    seed = f"composition-under-noise:{family}:{draw}"
    world = known(family, regime, f"training:{seed}")
    try:
        (first, second, check), trials, shape, actions = probe(world, seed)
        floor = world.interface.fixed_retreat
        goals = observed_goals(trials, shape, floor)
        exact = {action: effect for action in actions
                 if shape is not None and (effect := fit_action(first[action] + second[action], check[action], shape)) is not None}
        uncertain = checked_responses(first, second, check, actions)
        modal = {action: effect.nominal for action, effect in uncertain.items()}
    finally:
        world.close()
    for arm, models in zip(ARMS, (exact, modal, uncertain), strict=True):
        yield dict(family=family, regime=regime, draw=draw, arm=arm, goals=len(goals), spent=world.spent,
                   **result(family, regime, seed, arm, models, shape, goals))


def develop(family, shard, output):
    records = [row for mode in MODES[family] for draw in DRAWS[shard::4] for row in case(family, mode, draw)]
    output.mkdir(parents=True, exist_ok=True)
    write_csv(output / "draws.csv", records)
    summaries = []
    for regime in MODES[family]:
        for arm in ARMS:
            rows = [row for row in records if (row["regime"], row["arm"]) == (regime, arm)]
            summaries.append(dict(family=family, regime=regime, arm=arm, draws=len(rows), admitted=sum(r["admitted"] for r in rows),
                                  **{field: mean(row[field] for row in rows) for field in
                                     ("models", "goals", "proposal", "value", "alarms", "replans", "audit_cost")}))
    write_csv(output / "stochastic-composition.csv", summaries)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--family", choices=MODES, required=True)
    parser.add_argument("--shard", type=int, choices=range(4), required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    develop(args.family, args.shard, args.output)
