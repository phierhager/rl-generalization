"""Split goal-relative states where independent evidence changes action preference."""

import argparse
from collections import defaultdict
from pathlib import Path
from statistics import mean

import numpy as np

from confirmatory.study import write_csv
from online_study.experiment import UNINFORMATIVE
from online_study.learning import Controller, LearningState, PlanningModel, Representation
from wide_transfer.core import episode, select
from wide_transfer.develop import aligned_plan
from wide_transfer.encoding import category
from wide_transfer.envelope_audit_development import normalized_audit
from wide_transfer.envelope_learner import DeadlineController
from wide_transfer.evidence_budget import BUDGET
from wide_transfer.spatial_goal import GoalProjection
from wide_transfer.spatial_goal_development import FAMILIES, SpatialReadouts, examples
from wide_transfer.typed_portfolio import PortfolioFit


ARMS = ("typed", "relative_goal", "action_sensitive_view")
DRAWS = range(882000, 882016)


def learn(trials, world, encode):
    state = LearningState(world.interface, UNINFORMATIVE)
    state.models = state.models[:1]
    state.fallback_returns.append(world.interface.fixed_retreat)
    tokens = {}
    for trial in trials:
        observations = world.logs[trial.start]
        for readout in observations:
            key = id(readout)
            if key not in tokens:
                tokens[key] = encode(readout)
        trace = []
        for i, (remaining, action, result) in enumerate(trial.trace):
            if i + 1 < len(observations):
                result = result._replace(observation=tokens[id(observations[i + 1])])
            trace.append((remaining, action, result))
        state.learn(tokens[id(observations[0])], trace)
    return PlanningModel(state.models[0], state), tokens


def continuations(model):
    rows = [np.zeros(len(model.contexts))]
    weight = model.counts / (model.counts + 0.25)
    for _ in range(model.interface.horizon - 1):
        action_values = weight * model.values(rows[-1])
        action_values[:, model.fallback] = model.ref
        rows.append(action_values.max(axis=1))
    return rows


def fit_splits(trials, world, projection, tokens):
    cells = world.logs[trials[0].start][0][0]
    ax, ay = projection.anchor
    positions = [pos for pos in np.ndindex(cells.shape) if abs(pos[0] - ax) + abs(pos[1] - ay) <= 2]
    counts = [defaultdict(int), defaultdict(int)]
    sums = [defaultdict(float), defaultdict(float)]
    cap, fallback = world.interface.horizon, world.interface.fallback
    for fold in (0, 1):
        model, _ = learn(trials[1 - fold::2], world, lambda view: tokens[id(view)])
        continuation = continuations(model)
        for trial in trials[fold::2]:
            views = world.logs[trial.start]
            for i, (remaining, action, result) in enumerate(trial.trace):
                if remaining < 2 or action == fallback:
                    continue
                current = tokens[id(views[i])]
                following = model.indices.get((tokens[id(views[i + 1])],))
                target = float(result.reward)
                if not result.done and following is not None:
                    target += continuation[remaining - 1][following]
                context = current, min(2, 3 * (remaining - 1) // cap)
                for position in positions:
                    key = context, position, int(views[i][0][position]), action
                    counts[fold][key] += 1
                    sums[fold][key] += min(1.0, target)
    groups = defaultdict(lambda: defaultdict(list))
    for key in counts[0].keys() & counts[1].keys():
        if min(c[key] for c in counts) >= 3:
            context, position, tile, action = key
            groups[context, position][tile].append(action)

    best = {}
    for (context, position), tiles in sorted(groups.items()):
        supported = {tile: actions for tile, actions in tiles.items() if len(actions) >= 2}
        if len(supported) < 2:
            continue
        outcomes = []
        for fit, check in ((0, 1), (1, 0)):
            pooled = defaultdict(lambda: np.zeros(2))
            for tile, actions in supported.items():
                for action in actions:
                    key = context, position, tile, action
                    pooled[action] += (sums[fit][key], counts[fit][key])
            assessed, change = 0, 0.0
            for tile, actions in supported.items():
                keys = [(context, position, tile, action) for action in sorted(actions)]
                wanted = max(keys, key=lambda key: sums[fit][key] / counts[fit][key])
                existing = max(keys, key=lambda key: pooled[key[-1]][0] / pooled[key[-1]][1])
                weight = sum(counts[check][key] for key in keys)
                change += weight * (sums[check][wanted] / counts[check][wanted] - sums[check][existing] / counts[check][existing])
                assessed += weight
            outcomes.append(change / assessed)
        gain, state = min(outcomes), context[0]
        if gain > max(0.02, best[state][0] if state in best else 0.0):
            best[state] = gain, position, frozenset(supported)
    return best


def case(family, draw):
    seed = f"action-sensitive-view:{family}:{draw}"
    world = SpatialReadouts(family, f"training:{seed}", capture=True)
    reference = Controller(Representation(), world.interface.fallback)
    try:
        baseline = episode(world, 2, reference).returned
        fit = PortfolioFit(world.interface, seed, baseline)
        fit.advance(world, BUDGET.fit, effort=BUDGET.fit - world.spent)
        projection = GoalProjection(examples(fit.trials, world))
        typed = {name: DeadlineController(policy) for name, policy in fit.bank().items()}
        proposals, splits = {}, {}
        if projection.anchor is not None:
            coarse = lambda view: projection.token(view, False)
            model, tokens = learn(fit.trials, world, coarse)
            splits = fit_splits(fit.trials, world, projection, tokens)

            def selective(view):
                state = coarse(view)
                if state in splits:
                    _, position, supported = splits[state]
                    tile = int(view[0][position])
                    if tile in supported:
                        return category((state, tile))
                return state

            compact = aligned_plan(model, 0.25)
            split_model, _ = learn(fit.trials, world, selective)
            refined = aligned_plan(split_model, 0.25)
            for arm, encode, table in (("relative_goal", coarse, compact.table),
                                       ("action_sensitive_view", selective, {**compact.table, **refined.table})):
                proposals[arm] = encode, DeadlineController(Controller(Representation(), reference.fallback, table))
    finally:
        world.close()

    for arm in ARMS:
        encode, policy = proposals.get(arm, (None, DeadlineController(reference)))
        checking = SpatialReadouts(family, f"audit:{seed}", projection=encode)
        try:
            if arm == "typed":
                name, _ = select(checking, typed, BUDGET.screen)
                policy = typed[name]
            proof = normalized_audit(checking, policy, reference, 4096, 1, 0.0)
        finally:
            checking.close()
        validation = SpatialReadouts(family, f"validation:{seed}", projection=encode)
        try:
            horizon = validation.interface.horizon
            observed = mean(episode(validation, validation.spent + horizon + 1, policy).returned for _ in range(32))
        finally:
            validation.close()
        approved = proof["reason"] == "gain"
        yield dict(draw=draw, family=family, arm=arm, states=len(policy.table), splits=len(splits), approved=approved,
                   value=observed, gain=(observed - baseline) / (1 - baseline) if approved else 0.0)


def develop(family, shard, output):
    rows = [row for draw in DRAWS[shard::2] for row in case(family, draw)]
    output.mkdir(parents=True, exist_ok=True)
    write_csv(output / "draws.csv", rows)
    summary = []
    for arm in ARMS:
        group = [row for row in rows if row["arm"] == arm]
        summary.append(dict(family=family, arm=arm, draws=len(group), approved=sum(row["approved"] for row in group),
                            **{field: mean(row[field] for row in group) for field in ("states", "splits", "value", "gain")}))
    write_csv(output / "action-sensitive-view.csv", summary)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--family", choices=FAMILIES, required=True)
    parser.add_argument("--shard", type=int, choices=range(2), required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    develop(args.family, args.shard, args.output)
