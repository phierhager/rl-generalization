"""Diagnose whether missing successful endpoints limit continuous composition."""

import argparse
from pathlib import Path
from statistics import mean

from confirmatory.study import write_csv
from wide_transfer.envelope_witness import cup_plan
from wide_transfer.evidence_budget import BUDGET
from wide_transfer.repeated_action_fit import RepeatedActionFit
from wide_transfer.structured_witness import reacher
from wide_transfer.temporal_effect_development import FAMILIES, NumericalReadout, compare, examples
from wide_transfer.temporal_effects import TemporalEffects


DRAWS = range(899300, 899312)
ARMS = ("protected_endpoints", "additional_positive_endpoints")
ATTEMPTS = 24
PER_FOLD = 8


def positive_endpoints(family, seed):
    world = NumericalReadout(family, f"endpoint-diagnostic:{seed}")
    goals = [], []
    try:
        for index in range(ATTEMPTS):
            target = goals[index % 2]
            if len(target) >= PER_FOLD:
                continue
            world.reset()
            reward = 0.0
            if family == "reacher":
                reward = reacher(world.world, "stationary")
            else:
                for action in cup_plan(world.world, "stationary", f"endpoint-plan:{seed}:{index}"):
                    result = world.step(action)[1]
                    if result.done:
                        reward = result.reward
                        break
            if reward > world.interface.fixed_retreat:
                target.append(world.current.copy())
            world.truncate()
    finally:
        world.close()
    return goals


def case(family, draw):
    seed = f"goal-evidence:{family}:{draw}"
    world = NumericalReadout(family, f"protected:{seed}", capture=True)
    try:
        fitted = RepeatedActionFit(world.interface, seed, world.interface.fixed_retreat)
        fitted.advance(world, BUDGET.fit, BUDGET.fit)
        pairs, observed = examples(fitted.trials, world.logs, world.interface.fixed_retreat)
        commands = world.commands
    finally:
        world.close()
    additional = positive_endpoints(family, seed)
    enriched = tuple(original + extra for original, extra in zip(observed, additional, strict=True))
    for arm, goals in zip(ARMS, (observed, enriched), strict=True):
        fit = TemporalEffects(pairs, goals, commands)
        scores = compare(family, seed, {}, fit, "direct_effects")
        yield dict(draw=draw, family=family, arm=arm, identified=fit.valid, dimensions=getattr(fit, "dimension", 0),
                   logged_goals=sum(map(len, observed)), provided_goals=sum(map(len, goals)) - sum(map(len, observed)),
                   **scores)


def develop(family, shard, output):
    rows = [row for draw in DRAWS[shard::4] for row in case(family, draw)]
    output.mkdir(parents=True, exist_ok=True)
    write_csv(output / "draws.csv", rows)
    summary = []
    for arm in ARMS:
        group = [row for row in rows if row["arm"] == arm]
        summary.append(dict(family=family, arm=arm, draws=len(group), **{field: sum(row[field] for row in group)
                            for field in ("identified", "admitted")}, **{field: mean(row[field] for row in group)
                            for field in ("logged_goals", "provided_goals", "dimensions", "value", "released", "interactions")}))
    write_csv(output / "goal-evidence.csv", summary)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--family", choices=FAMILIES, required=True)
    parser.add_argument("--shard", type=int, choices=range(4), required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    develop(args.family, args.shard, args.output)
