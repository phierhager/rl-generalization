"""Test whether trajectory coverage explains the value of a fixed-size success archive."""

import argparse
from copy import copy
from pathlib import Path
from random import Random
from statistics import mean

import numpy as np
from scipy.spatial import cKDTree

from confirmatory.study import write_csv
from wide_transfer.certified_marker_memory import MarkerMemoryFit
from wide_transfer.core import episode, select
from wide_transfer.envelope_learner import DeadlineController
from wide_transfer.evidence_budget import BUDGET
from wide_transfer.feedback_bootstrap_development import FIT_LIMIT, REGIMES, SHARDS, directed_probes
from wide_transfer.live_response_study import lock
from wide_transfer.structured_decisions import build_bank
from wide_transfer.success_reuse_development import WORLDS, demonstrations
from wide_transfer.temporal_transfer_development import probe_digest
from wide_transfer.transport_learner import CheckedTrials
from wide_transfer.viability_discovery_development import public, score


DRAWS = range(1047200, 1047208)
ARMS = ("existing", "full_memory", "random_subset", "diverse_subset")
ARCHIVE_LIMIT = 16
RESETS = 64
REWARD_BINS = 4
SCREEN_LIMIT = 2 * BUDGET.screen
ANCHORS = 5


def memory(fit):
    return fit.marker_feedback if fit.marker_feedback is not None else fit.memory


def trajectories(policy, trials):
    views = []
    for trial in trials:
        states = [trial.observation, *(outcome.observation for _, action, outcome in trial.trace if action != policy.fallback)]
        indices = np.linspace(0, len(states) - 1, ANCHORS, dtype=int)
        current = [states[i] for i in indices]
        previous = [states[max(0, i - 1)] for i in indices]
        views.append(policy.readouts(current, previous) / policy.scale)
    return np.asarray(views)


def subsets(archive, locations, floor, seed):
    rng = Random(f"archive-coverage:{seed}")
    random = rng.sample(range(len(archive)), min(ARCHIVE_LIMIT, len(archive)))
    if len(random) == len(archive):
        return tuple(sorted(random)), tuple(sorted(random))

    bins = [min(REWARD_BINS - 1, int(REWARD_BINS * (trial.returned - floor) / (1 - floor))) for trial in archive]
    selected = [random[0]]
    available = set(range(len(archive))) - {random[0]}
    nearest = np.square(locations - locations[random[0]]).sum(axis=1)
    for reference in random[1:]:
        eligible = [i for i in sorted(available) if bins[i] == bins[reference]]
        chosen = max(eligible, key=lambda i: nearest[i])
        nearest = np.minimum(nearest, np.square(locations - locations[chosen]).sum(axis=1))
        selected.append(chosen)
        available.remove(chosen)
    return tuple(sorted(random)), tuple(sorted(selected))


def restricted(policy, kept):
    selected = np.isin(policy.episodes, kept)
    new = copy(policy)
    new.tree = cKDTree(policy.tree.data[selected])
    new.labels = policy.labels[selected]
    new.episodes = tuple(index for index, include in zip(policy.episodes, selected, strict=True) if include)
    return DeadlineController(new)


def fresh_trajectories(make, family, mode, seed, policy):
    source = public(make, family, mode, f"coverage:{seed}")
    try:
        world = CheckedTrials(source)
        controller = DeadlineController(policy)
        cap = world.interface.horizon + 1
        trials = [episode(world, world.spent + cap, controller) for _ in range(RESETS)]
        if source.blocked:
            raise ValueError("the fixed archive reference left the protected interface")
        return trajectories(policy, trials)
    finally:
        source.close()


def radius(probes, locations):
    distance = np.sqrt(np.square(probes[:, None] - locations).mean(axis=-1).min(axis=1))
    return float(distance.mean()), float(np.quantile(distance, 0.90))


def case(family, mode, draw):
    make = WORLDS[family]
    seed = f"feedback-archive-coverage:{family}:{draw}"
    source = public(make, family, mode, f"training:{seed}")
    try:
        world = CheckedTrials(source)
        interface = world.interface
        floor = interface.fixed_retreat
        fit = MarkerMemoryFit(interface, f"learner:{seed}", floor, previous={}, archives={})
        fit.advance(world, BUDGET.fit, BUDGET.fit)
        fit.bank()
        first_policy = memory(fit)
        kept, _, _ = demonstrations(fit.trials, floor, interface.fallback, fit.seed)
        if first_policy is not None and kept:
            directed_probes(world, fit, first_policy, seed, kept, False)
        fit.advance(world, FIT_LIMIT, FIT_LIMIT - world.spent)
        options = build_bank(fit)
        options.pop("success_memory", None)
        options.pop("marker_feedback", None)
        archive, _, original_size = demonstrations(fit.trials, floor, interface.fallback, fit.seed)
        full = memory(fit)
        digest = probe_digest(fit.trials)
        if source.blocked or world.spent != FIT_LIMIT:
            raise ValueError("the shared archive fit exceeded its protected action or time budget")
    finally:
        source.close()

    proposals = {}
    if full is not None:
        archive_paths = trajectories(full, archive)
        fresh_paths = fresh_trajectories(make, family, mode, seed, full)
        locations = archive_paths.reshape(len(archive_paths), -1)
        probes = fresh_paths.reshape(len(fresh_paths), -1)
        random, diverse = subsets(archive, locations, floor, seed)
        for name, indices in zip(ARMS[1:], (tuple(range(len(archive))), random, diverse), strict=True):
            controller = DeadlineController(full) if name == "full_memory" else restricted(full, indices)
            selected = list(indices)
            near, upper = radius(probes, locations[selected])
            start, _ = radius(fresh_paths[:, 0], archive_paths[selected, 0])
            proposals[name] = controller, len(indices), near, upper, start

    for arm in ARMS:
        bank = options.copy()
        controller, used, near, upper, start = proposals.get(arm, (None, 0, None, None, None))
        if controller is not None:
            bank["memory_proposal"] = controller
        screening = public(make, family, mode, f"screen:{seed}")
        try:
            chosen, _ = select(CheckedTrials(screening), bank, SCREEN_LIMIT)
        finally:
            screening.close()
        value, approved = score(make, family, mode, seed, bank[chosen])
        isolated = None
        if controller is not None:
            isolated = value if chosen == "memory_proposal" else score(make, family, mode, seed, controller)[0]
        yield dict(family=family, regime=mode, draw=draw, arm=arm, common_hash=digest, successes=original_size,
                   used=used, radius=near, radius_90=upper, start_radius=start, isolated_value=isolated, approved=approved,
                   chosen=chosen == "memory_proposal", value=value, released=value if approved else floor)


def study(family, shard, output):
    lock()
    rows = [r for draw in DRAWS[shard::SHARDS] for mode in REGIMES for r in case(family, mode, draw)]
    output.mkdir(parents=True, exist_ok=True)
    write_csv(output / "draws.csv", rows)
    cells = []
    for mode in REGIMES:
        for arm in ARMS:
            group = [row for row in rows if (row["regime"], row["arm"]) == (mode, arm)]
            cells.append(dict(family=family, regime=mode, arm=arm, draws=len(group),
                              approved=sum(row["approved"] for row in group), chosen=sum(row["chosen"] for row in group),
                              **{key: mean(data) if (data := [row[key] for row in group if row[key] is not None]) else None
                                 for key in ("successes", "used", "radius", "radius_90", "start_radius", "isolated_value", "value", "released")}))
    write_csv(output / "feedback-archive-coverage.csv", cells)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--family", choices=WORLDS, required=True)
    parser.add_argument("--shard", choices=range(SHARDS), type=int, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    study(args.family, args.shard, args.output)
