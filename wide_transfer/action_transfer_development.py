"""Test a supported controller with a single response-based action departure."""

import argparse
from collections import defaultdict
from pathlib import Path
from statistics import mean

import numpy as np

from confirmatory.study import write_csv
from online_study.learning import Controller, PlanningModel, Representation
from wide_transfer.core import episode
from wide_transfer.develop import aligned_plan
from wide_transfer.envelope_learner import DeadlineController
from wide_transfer.evidence_budget import BUDGET
from wide_transfer.incumbent_learning_development import compare_returns
from wide_transfer.response_partition_development import FAMILIES, action_rows, environment, quotient
from wide_transfer.typed_portfolio import PortfolioFit


DRAWS = range(870000, 870016)
ARMS = ("strict_peers", "compatible_peers")


def borrowed_choices(model, labels):
    groups = defaultdict(list)
    for i, context in enumerate(model.contexts):
        if context[0] in labels:
            groups[labels[context[0]]].append(i)
    supported = model.counts >= 3
    radius = np.sqrt(np.log(2) / (2 * np.maximum(1, model.counts)))
    values = np.zeros(len(model.contexts))
    table = {}
    for remaining in range(1, model.interface.horizon + 1):
        returns = model.values(values)
        values = returns.max(axis=1)
        if remaining == 1:
            continue
        for peers in groups.values():
            lower = np.where(supported[peers], returns[peers] - radius[peers], np.inf).min(axis=0)
            lower[np.isinf(lower)] = -np.inf
            lower[model.fallback] = -np.inf
            for index in peers:
                available = np.where(model.counts[index] == 0, lower, -np.inf)
                action = int(available.argmax())
                if available[action] > values[index] + 0.05:
                    table[model.contexts[index][0], remaining] = model.actions[action]
    return table


class OneDeparture:
    def __init__(self, base, choices, support):
        self.base, self.choices, self.support = base, choices, support
        self.fallback = base.fallback
        self.representation = self
        self.guards = {((context[0], used), action): outcome for (context, action), outcome in base.guards.items()
                       for used in (False, True)}
        self.table = {}

    def start(self, observation):
        return observation, False

    def advance(self, context, action, observation):
        previous, used = context
        return observation, used or (action != self.fallback and (previous, action) not in self.support)

    def action(self, context, remaining, abort=False):
        if abort or remaining == 1:
            return self.fallback
        observation, used = context
        if not used:
            transfer = self.choices.get((observation, remaining))
            if transfer is not None:
                return transfer
        return self.base.action((observation,), remaining)


def value(family, seed, policy, support):
    world = environment(family, seed)
    try:
        horizon = world.interface.horizon
        values, count, unsupported = [], 0, 0
        for _ in range(32):
            trial = episode(world, world.spent + horizon + 1, policy)
            values.append(trial.returned)
            observation = trial.observation
            for _, action, result in trial.trace:
                if action != world.interface.fallback:
                    count += 1
                    unsupported += (observation, action) not in support
                observation = result.observation
        return mean(values), unsupported / count if count else 0.0
    finally:
        world.close()


def case(family, draw):
    seed = f"action-transfer:{family}:{draw}"
    world = environment(family, f"training:{seed}")
    reference = Controller(Representation(), world.interface.fallback)
    try:
        baseline = episode(world, 2, reference).returned
        fit = PortfolioFit(world.interface, seed, baseline)
        fit.advance(world, BUDGET.fit, effort=BUDGET.fit - world.spent)
        states, rows = action_rows(fit.trials, world.interface.fallback)
        model = PlanningModel(fit.state.models[0], fit.state)
        base = aligned_plan(model, 0.25)
        guard = DeadlineController(base)
        choices = {arm: borrowed_choices(model, quotient(states, rows, arm == "compatible_peers")) for arm in ARMS}
    finally:
        world.close()
    base_value, base_unsupported = value(family, f"evaluation:{seed}", guard, rows)

    for arm in ARMS:
        candidate = OneDeparture(base, choices[arm], rows)
        if choices[arm]:
            world = environment(family, f"audit:{seed}")
            try:
                bound, pairs = compare_returns(world, candidate, guard, BUDGET.repair_total)
            finally:
                world.close()
        else:
            bound, pairs = 0.0, 0
        chosen, new_unsupported = value(family, f"evaluation:{seed}", candidate, rows)
        yield dict(family=family, draw=draw, arm=arm, proposed=bool(choices[arm]), certified=bound > 0,
                   audited_pairs=pairs, base_value=base_value, candidate_value=chosen,
                   released_value=chosen if bound > 0 else base_value, base_unsupported=base_unsupported,
                   candidate_unsupported=new_unsupported, point_gain=(chosen - base_value) / (1 - baseline))


def develop(family, shard, output):
    rows = [row for draw in DRAWS[shard::2] for row in case(family, draw)]
    output.mkdir(parents=True, exist_ok=True)
    write_csv(output / "draws.csv", rows)
    summary = []
    for arm in ARMS:
        group = [row for row in rows if row["arm"] == arm]
        metrics = {field: mean(row[field] for row in group) for field in
                   ("base_value", "candidate_value", "released_value", "base_unsupported", "candidate_unsupported", "point_gain")}
        summary.append(dict(family=family, arm=arm, draws=len(group), proposed=sum(row["proposed"] for row in group),
                            certified=sum(row["certified"] for row in group), **metrics))
    write_csv(output / "action-transfer.csv", summary)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--family", choices=FAMILIES, required=True)
    parser.add_argument("--shard", type=int, choices=range(2), required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    develop(args.family, args.shard, args.output)
