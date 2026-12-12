"""Check whether local conditional effects transfer to unfamiliar board positions."""

import argparse
from collections import defaultdict
from pathlib import Path
from random import Random
from statistics import mean

import numpy as np

from confirmatory.study import write_csv
from wide_transfer.archived_panel import ArchiveEpisodes
from wide_transfer.core import episode
from wide_transfer.envelope_learner import DeadlineController
from wide_transfer.evidence_budget import BUDGET
from wide_transfer.local_patch_effects import fit_local
from wide_transfer.local_replan_development import WORLDS as DISCLOSED
from wide_transfer.program_bank_development import checked
from wide_transfer.replanning_fit import ReplanningFit
from wide_transfer.spatial_controller import SpatialController
from wide_transfer.spatial_fit import MAX_CELLS, ContextPulse, observed_goals
from wide_transfer.spatial_hypotheses import fit_action
from wide_transfer.spatial_search import StructuredSearch, view
from wide_transfer.transport_learner import CheckedTrials
from wide_transfer.verify_replanning import verify_replanning


WORLDS = dict(boxoban=ArchiveEpisodes, cube=DISCLOSED["cube"], maze=DISCLOSED["maze"])
ARMS = ("sealed_size_limit", "expanded_global", "local_patch")
REGIMES = ("stationary", "observation", "actions")
DRAWS = range(900300, 900306)
SHARDS = 3
RESETS = 24
DIAGNOSTIC_CAP = 2048
MAX_BOARD_CELLS = 144


def transitions(trials, shape, actions):
    result, episodes = defaultdict(list), defaultdict(int)
    for trial in trials:
        observation = trial.observation
        seen = set()
        for _, action, outcome in trial.trace:
            before, after = view(observation), view(outcome.observation)
            observation = outcome.observation
            if action not in actions or before is None or after is None or before.shape != shape or after.shape != shape:
                continue
            result[action].append((before.ravel(), after.ravel()))
            seen.add(action)
        for action in seen:
            episodes[action] += 1
    return result, episodes


def collect(make, family, mode, seed):
    environment = make(family, mode, 0, f"training:{seed}")
    try:
        world = CheckedTrials(environment)
        interface = world.interface
        if not interface.can_preserve_retreat:
            raise ValueError("the development probes require a checked outcome floor")
        fit = ReplanningFit(interface, f"learner:{seed}", interface.fixed_retreat, previous={}, archives={})
        fit.advance(world, BUDGET.fit, BUDGET.fit)
        if world.spent > BUDGET.fit or environment.blocked:
            raise ValueError("the common development fit violated its protected interaction cap")
        return fit.trials, interface, world.spent
    finally:
        environment.close()


def test_responses(make, family, mode, seed, interface, actions):
    environment = make(family, mode, 0, f"response-testing:{seed}")
    rng = Random(f"response-commands:{seed}")
    trials = []
    try:
        world = CheckedTrials(environment)
        max_length = min(interface.horizon - 1, 32)
        while world.spent + max_length + 2 <= DIAGNOSTIC_CAP:
            length = rng.randint(1, max_length)
            path = tuple(rng.choices(actions, k=length))
            candidate = DeadlineController(ContextPulse(path, interface.horizon, interface.fallback))
            trials.append(episode(world, DIAGNOSTIC_CAP, candidate))
        if environment.blocked:
            raise ValueError("the response test used a command outside the protected catalogue")
        return trials, world.spent
    finally:
        environment.close()


def models(shape, actions, train, validate, finder):
    discovery, first = train
    checked_rows, second = validate
    found = {action: finder(discovery[action], checked_rows[action], shape) for action in actions
             if min(first[action], second[action]) >= 3}
    return {action: effect for action, effect in found.items() if effect is not None}


def statistics(predictions, challenge, train, validate):
    total, issued, correct, novel, new_correct, new_issued = 0, 0, 0, 0, 0, 0
    for action, trials in challenge.items():
        total += len(trials)
        seen = {before.tobytes() for before, _ in (*train[0][action], *validate[0][action])}
        unsupported = np.asarray([before.tobytes() not in seen for before, _ in trials])
        novel += int(unsupported.sum())
        if action not in predictions:
            continue
        before, after = (np.asarray(column) for column in zip(*trials, strict=True))
        result, accepted = predictions[action].predict(before)
        matched = accepted & (result == after).all(axis=-1)
        issued += int(accepted.sum())
        correct += int(matched.sum())
        new_issued += int((accepted & unsupported).sum())
        new_correct += int((matched & unsupported).sum())
    return dict(response_rows=total, forecasts=issued, accurate=correct, novel_rows=novel,
                novel_forecasts=new_issued, novel_accurate=new_correct)


def assess(make, family, mode, seed, policy, horizon):
    checking = make(family, mode, 0, f"gain-audit:{seed}")
    try:
        approved = checked(checking, policy)
    finally:
        checking.close()
    scoring = make(family, mode, 0, f"gain-score:{seed}")
    try:
        safe = CheckedTrials(scoring)
        values = [episode(safe, safe.spent + horizon + 1, policy).returned for _ in range(RESETS)]
        return mean(values), approved
    finally:
        scoring.close()


def case(family, mode, draw):
    make = WORLDS[family]
    seed = f"local-patches:{family}:{draw}"
    trials, interface, spent = collect(make, family, mode, seed)
    shape = next((array.shape for trial in trials if (array := view(trial.observation)) is not None), None)
    if shape is None or not 1 < shape[0] * shape[1] <= MAX_BOARD_CELLS:
        raise ValueError("the development family has no eligible public board")
    floor, horizon = interface.fixed_retreat, interface.horizon
    actions = tuple(sorted((set(interface.protected) & set(interface.deployment)) - {interface.fallback}))
    fit, check = (transitions(trials[fold::2], shape, actions) for fold in range(2))
    evaluation, test_spent = test_responses(make, family, mode, seed, interface, actions)
    challenge, _ = transitions(evaluation, shape, actions)
    global_models = models(shape, actions, fit, check, fit_action)
    local_models = models(shape, actions, fit, check, fit_local)
    limited_models = global_models if shape[0] * shape[1] <= MAX_CELLS else {}
    goals = observed_goals(trials, shape, floor)
    for arm, found in zip(ARMS, (limited_models, global_models, local_models), strict=True):
        if goals and found:
            candidate = SpatialController(StructuredSearch(found, shape, goals), horizon, interface.fallback, floor)
            gain, approved = assess(make, family, mode, seed, DeadlineController(candidate), horizon)
        else:
            gain, approved = floor, False
        yield dict(family=family, regime=mode, draw=draw, arm=arm, cells=shape[0] * shape[1],
                   fit_interactions=spent, response_test_interactions=test_spent,
                   reward_episodes=sum(t.returned > floor for t in trials), observed_goals=len(goals),
                   actions_modeled=len(found), value=gain, approved=approved, released=gain if approved else floor,
                   **statistics(found, challenge, fit, check))


def study(family, shard, output):
    verify_replanning()
    rows = [row for mode in REGIMES for draw in DRAWS[shard::SHARDS] for row in case(family, mode, draw)]
    output.mkdir(parents=True, exist_ok=True)
    write_csv(output / "draws.csv", rows)
    cells = []
    for mode in REGIMES:
        for arm in ARMS:
            group = [row for row in rows if (row["regime"], row["arm"]) == (mode, arm)]
            cells.append(dict(family=family, regime=mode, arm=arm, draws=len(group),
                              approving=sum(row["approved"] for row in group),
                              **{field: mean(row[field] for row in group) for field in
                                 ("actions_modeled", "observed_goals", "value", "released")},
                              **{field: sum(row[field] for row in group) for field in
                                 ("response_rows", "forecasts", "accurate", "novel_rows", "novel_forecasts", "novel_accurate")}))
    write_csv(output / "local-patches.csv", cells)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--family", choices=WORLDS, required=True)
    parser.add_argument("--shard", type=int, choices=range(SHARDS), required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    study(args.family, args.shard, args.output)
