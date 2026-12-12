"""Test what the observations before and after a reward can identify."""

import argparse
from pathlib import Path
from statistics import mean

import numpy as np

from confirmatory.study import write_csv
from online_study.experiment import UNINFORMATIVE
from online_study.learning import Controller, LearningState, PlanningModel, Representation
from wide_transfer.core import episode, select
from wide_transfer.develop import aligned_plan
from wide_transfer.envelope_audit_development import normalized_audit
from wide_transfer.envelope_learner import DeadlineController
from wide_transfer.evidence_budget import BUDGET
from wide_transfer.improvement_learner import learn_trial
from wide_transfer.repair_window_development import environment as known_environment
from wide_transfer.spatial_goal import GoalProjection
from wide_transfer.structured_fit import GoalRepresentation, ProjectedController, views
from wide_transfer.structured_panel import StructuredEpisodes
from wide_transfer.typed_portfolio import PortfolioFit


FAMILIES = ("freeway", "babyai")
EXPLORE = ("typed", "persistent")
ARMS = ("typed", "post_outcome", "pre_outcome")
DRAWS = range(889000, 889016)


def environment(family, seed):
    factory = StructuredEpisodes if family == "freeway" else known_environment
    return factory(family, "stationary", 0, seed)


class RepeatedAction:
    representation = Representation()

    def __init__(self, action, fallback):
        self.command, self.fallback = action, fallback
        self.guards, self.table = {}, {}

    def action(self, context, remaining, abort=False):
        return self.fallback if abort or remaining == 1 else self.command


def repeated_probes(world, fitted, budget):
    actions = [action for action in world.interface.protected if action != world.interface.fallback]
    horizon = world.interface.horizon
    policies = [RepeatedAction(action, world.interface.fallback) for action in actions]
    while world.spent + len(policies) * (horizon + 1) <= budget:
        for policy in policies:
            trial = episode(world, budget, policy)
            learn_trial(fitted, trial, world.interface.fallback)


def samples(trials, baseline):
    folds = [[[], [], []], [[], [], []]]
    for i, trial in enumerate(trials):
        history = views(trial)
        fold = folds[i % 2]
        succeeded = trial.returned > baseline
        if succeeded and len(history) >= 2 and history[-1] is not None and history[-2] is not None:
            fold[1].append(history[-1])
            fold[2].append(history[-2])
        background = [frame for frame in history[:len(history) - 2 * int(succeeded)] if frame is not None]
        if background:
            positions = np.linspace(0, len(background) - 1, min(6, len(background)), dtype=int)
            fold[0].extend(background[position] for position in positions)
    return folds


def goal_policy(fitted, projection, reference):
    if projection.anchor is None:
        return DeadlineController(reference)
    encoder = GoalRepresentation(projection)
    state = LearningState(fitted.state.interface, UNINFORMATIVE)
    state.models = state.models[:1]
    state.fallback_returns.append(fitted.state.reference)
    for trial in fitted.trials:
        trace = [(remaining, action, result._replace(observation=encoder.start(result.observation)[0]))
                 for remaining, action, result in trial.trace]
        state.learn(encoder.start(trial.observation)[0], trace)
    model = PlanningModel(state.models[0], state)
    return DeadlineController(ProjectedController(aligned_plan(model, 0.25), projection))


def case(family, draw, exploration):
    seed = f"event-alignment:{family}:{draw}"
    world = environment(family, f"training:{seed}")
    reference = Controller(Representation(), world.interface.fallback)
    try:
        baseline = episode(world, 2, reference).returned
        fit = PortfolioFit(world.interface, seed, baseline)
        if exploration == "persistent":
            repeated_probes(world, fit, BUDGET.fit // 4)
        fit.advance(world, BUDGET.fit, BUDGET.fit - world.spent)
        bank = {name: DeadlineController(policy) for name, policy in fit.bank().items()}
        folds = samples(fit.trials, baseline)
        post = GoalProjection([(fold[0], fold[1]) for fold in folds])
        pre = GoalProjection([(fold[0], fold[2]) for fold in folds])
        proposals = {arm: goal_policy(fit, projection, reference)
                     for arm, projection in (("post_outcome", post), ("pre_outcome", pre))}
        identified = {"typed": False, "post_outcome": post.anchor is not None, "pre_outcome": pre.anchor is not None}
    finally:
        world.close()

    for arm in ARMS:
        world = environment(family, f"audit:{seed}")
        try:
            if arm == "typed":
                candidate, _ = select(world, bank, BUDGET.screen)
                policy = bank[candidate]
            else:
                policy = proposals[arm]
            proof = normalized_audit(world, policy, reference, 4096, 1, 0.0)
        finally:
            world.close()
        world = environment(family, f"evaluation:{seed}")
        try:
            cap = world.interface.horizon + 1
            measured = mean(episode(world, world.spent + cap, policy).returned for _ in range(32))
        finally:
            world.close()
        certified = proof["bound"] > 0
        yield dict(draw=draw, family=family, arm=arm, exploration=exploration, certified=certified,
                   enough_repeats=all(len(fold[1]) >= 3 for fold in folds), successes=sum(len(fold[1]) for fold in folds),
                   identified=identified[arm], value=measured, gain=(measured - baseline) / (1 - baseline) if certified else 0.0)


def develop(family, shard, output):
    rows = [row for draw in DRAWS[shard::2] for method in EXPLORE for row in case(family, draw, method)]
    output.mkdir(parents=True, exist_ok=True)
    write_csv(output / "draws.csv", rows)
    summary = []
    for method in EXPLORE:
        for arm in ARMS:
            group = [row for row in rows if row["arm"] == arm and row["exploration"] == method]
            summary.append(dict(family=family, arm=arm, exploration=method, draws=len(group),
                                **{field: sum(row[field] for row in group) for field in ("enough_repeats", "identified", "certified")},
                                **{field: mean(row[field] for row in group) for field in ("successes", "value", "gain")}))
    write_csv(output / "event-alignment.csv", summary)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--family", choices=FAMILIES, required=True)
    parser.add_argument("--shard", type=int, choices=range(2), required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    develop(args.family, args.shard, args.output)
