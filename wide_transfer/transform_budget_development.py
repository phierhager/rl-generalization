"""Measure how much protected interaction identifies useful action transforms."""

import argparse
from collections import Counter, defaultdict
from pathlib import Path
from random import Random
from statistics import mean

import numpy as np

from confirmatory.study import write_csv
from online_study.learning import Controller, Representation
from wide_transfer.core import episode
from wide_transfer.envelope_audit_development import normalized_audit
from wide_transfer.envelope_learner import DeadlineController
from wide_transfer.spatial_permutation import fit_permutation
from wide_transfer.spatial_permutation_development import SearchPolicy, StructuredSearch, environment, evaluate, view


FAMILIES = ("cube", "freeway")
BUDGETS = (192, 384, 768, 1536)
DRAWS = range(894000, 894016)


class Pulse:
    representation = Representation()

    def __init__(self, horizon, fallback):
        self.horizon, self.fallback = horizon, fallback
        self.table, self.guards = {}, {}

    def action(self, context, remaining, abort=False):
        return self.command if remaining == self.horizon and not abort else self.fallback


def learn(family, seed):
    world = environment(family, f"probing:{seed}")
    actions = [action for action in world.interface.protected if action != world.interface.fallback]
    rng = Random(f"ordering:{seed}")
    probe = Pulse(world.interface.horizon, world.interface.fallback)
    splits, support = [defaultdict(list), defaultdict(list)], set()
    actions_per_round = len(actions)
    index, order, shape = 0, [], None
    try:
        for budget in BUDGETS:
            while world.spent + 3 <= budget:
                if not order:
                    order = actions.copy()
                    rng.shuffle(order)
                probe.command = order.pop()
                trial = episode(world, budget, probe)
                result = trial.trace[0][2]
                support.add((trial.observation, probe.command))
                before, after = view(trial.observation), view(result.observation)
                if before is not None and after is not None:
                    if shape is None:
                        shape = before.shape
                    if before.shape == shape and after.shape == shape:
                        splits[(index // actions_per_round) % 2][probe.command].append((before.ravel(), after.ravel()))
                index += 1
            count, models = Counter(), {}
            if shape is not None:
                for action in actions:
                    model, status = fit_permutation(splits[0][action], splits[1][action], int(np.prod(shape)))
                    count[status] += 1
                    if model is not None:
                        models[action] = model
            yield budget, world.spent, probe, StructuredSearch(models, shape, ()), support, count
    finally:
        world.close()


def case(family, draw):
    seed = f"transform-budget:{family}:{draw}"
    for budget, protected, probe, search, support, counts in learn(family, seed):
        candidate = DeadlineController(SearchPolicy(search, probe.horizon, probe.fallback))
        reference = Controller(Representation(), probe.fallback)
        checking = environment(family, f"audit:{seed}")
        try:
            baseline = checking.interface.fixed_retreat
            approved = False
            if search.models:
                proof = normalized_audit(checking, candidate, reference, 4096, 1, 0.0)
                approved = proof["bound"] > 0
            audited = checking.spent
        finally:
            checking.close()
        value, outside, invalidated = evaluate(family, seed, candidate, support)
        yield dict(draw=draw, family=family, budget=budget, protected=protected, audited=audited,
                   identified=sum(model.identified for model in search.models.values()),
                   maps=len(search.models), contradicted=counts["contradicted_fit"] + counts["contradicted_check"],
                   approved=approved, outside_support=outside, value=value, invalidated=invalidated,
                   gain=(value - baseline) / (1 - baseline) if approved else 0.0)


def develop(family, shard, output):
    rows = [row for draw in DRAWS[shard::2] for row in case(family, draw)]
    output.mkdir(parents=True, exist_ok=True)
    write_csv(output / "draws.csv", rows)
    summary = []
    for budget in BUDGETS:
        group = [row for row in rows if row["budget"] == budget]
        summary.append(dict(family=family, budget=budget, draws=len(group), approved=sum(row["approved"] for row in group),
                            **{field: mean(row[field] for row in group) for field in
                               ("protected", "audited", "identified", "maps", "contradicted", "outside_support",
                                "value", "gain", "invalidated")}))
    write_csv(output / "transform-budget.csv", summary)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--family", choices=FAMILIES, required=True)
    parser.add_argument("--shard", type=int, choices=range(2), required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    develop(args.family, args.shard, args.output)
