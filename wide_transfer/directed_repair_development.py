"""Compare protected command probes by the gains their answers can preserve."""

import argparse
from pathlib import Path
from random import Random
from statistics import mean

import numpy as np

from confirmatory.study import write_csv
from wide_transfer.availability_rebind_development import (FIT_LIMIT, PROBE_LIMIT, compare, compatible_mapping,
                                                           proposal)
from wide_transfer.availability_structure_development import WORLDS, binary, fields, matched_blocks
from wide_transfer.certified_available_feedback import AvailableMemory, AvailableMemoryFit, restore
from wide_transfer.certified_feedback_study import lock as lock_feedback
from wide_transfer.certified_marker_memory import MarkerMemoryFit
from wide_transfer.core import episode
from wide_transfer.envelope_learner import DeadlineController
from wide_transfer.live_response_evaluation import ASSESSMENT_RESETS
from wide_transfer.live_success_memory_development import with_memory
from wide_transfer.live_response_study import lock as lock_live
from wide_transfer.spatial_permutation import perfect_matching
from wide_transfer.transport_learner import CheckedTrials
from wide_transfer.verify_available_feedback import verify_available_feedback
from wide_transfer.viability_discovery_development import public, records


DRAWS = range(1051100, 1051108)
SHARDS = 4
REGIMES = ("stationary", "actions", "dynamics", "observation", "objective")
ARMS = ("ordinary", "uniform_information", "gain_information")
DOSES = (1024, 2048, PROBE_LIMIT)
PRIOR_ROLLOUTS = ASSESSMENT_RESETS


def elimination_scores(observation, blocks, weights):
    """For each new command, count the least weight either answer would eliminate."""
    size = len(weights)
    compatible = np.ones((2, size, size), dtype=bool)
    for block, old, current in blocks:
        values = observation[block]
        if values.shape != weights.shape or not binary(values).all():
            return np.zeros(size)
        for label in (0, 1):
            possible = (current & (values == label)).astype(np.int16) @ old.T
            compatible[label] &= possible > 0
    affected = compatible.any(axis=0)
    eliminated = (affected[None, :, :] & ~compatible) @ weights
    return eliminated.min(axis=0)


class DirectedProbes:
    def __init__(self, world, policy, weights, seed):
        self.world, self.interface = world, world.interface
        self.actions = tuple(map(int, policy.actions))
        self.index = {action: i for i, action in enumerate(self.actions)}
        self.blocks = tuple((block, match.allowed.astype(np.int16)) for block, match in policy.models)
        self.weights = weights
        self.rng = Random(f"directed-probes:{seed}")
        self.folds = [[np.ones_like(old, dtype=bool) for _, old in self.blocks] for _ in range(2)]
        self.calls = self.changed = 0
        self.fold = 1

    @property
    def spent(self):
        return self.world.spent

    @property
    def remaining(self):
        return self.world.remaining

    def reset(self):
        self.fold = 1 - self.fold
        self.observation = self.world.reset()
        return self.observation

    def step(self, action):
        field_values = None
        if self.remaining > 1 and action in self.index:
            self.calls += 1
            field_values = fields(self.observation)
            live_blocks = [(block, old, new) for (block, old), new in zip(self.blocks, self.folds[self.fold], strict=True)
                           if new is not None and len(field_values[block]) == len(self.actions)
                           and binary(field_values[block]).all()]
            if self.calls % 2 == 0 and live_blocks:
                scores = elimination_scores(field_values, live_blocks, self.weights)
                if scores.max() > 0:
                    selected = self.actions[int(self.rng.choice(np.flatnonzero(scores == scores.max())))]
                    self.changed += selected != action
                    action = selected
        executed, result = self.world.step(action)
        if field_values is not None and executed in self.index:
            live = not result.done or result.reward > self.interface.fixed_retreat
            for i, (block, _) in enumerate(self.blocks):
                edges, values = self.folds[self.fold][i], field_values[block]
                if edges is None:
                    continue
                if len(values) != len(self.actions) or not binary(values).all():
                    self.folds[self.fold][i] = None
                    continue
                row = edges[self.index[executed]]
                revised = row & (values == live)
                if not np.array_equal(revised, row):
                    row[:] = revised
                    match = perfect_matching(edges)
                    self.folds[self.fold][i] = match.allowed if match is not None else None
        self.observation = result.observation
        return executed, result

    def truncate(self):
        self.world.truncate()


def old_paths(make, family, seed, record, actions):
    environment = public(make, family, "stationary", f"priority:{seed}")
    try:
        world = CheckedTrials(environment)
        horizon, floor = world.interface.horizon, world.interface.fixed_retreat
        fallback = world.interface.fallback
        policy = restore(record, horizon)
        paths = []
        for _ in range(PRIOR_ROLLOUTS):
            trial = episode(world, world.spent + horizon + 1, policy)
            used = {action for _, action, _ in trial.trace if action != fallback}
            if not used <= set(actions):
                raise ValueError("the original controller left the availability catalogue")
            paths.append((used, max(0.0, trial.returned - floor)))
        if environment.blocked:
            raise ValueError("the priority rollouts left the protected command catalogue")
        return paths, world.spent
    finally:
        environment.close()


def evidence(make, family, regime, seed, policy, priorities, arm):
    environment = public(make, family, regime, f"probes:{seed}")
    try:
        world = CheckedTrials(environment)
        floor, fallback = world.interface.fixed_retreat, world.interface.fallback
        actions = tuple(map(int, policy.actions))
        fit = MarkerMemoryFit(world.interface, f"probe-fit:{seed}", floor, previous={}, archives={})
        probe = world if arm == "ordinary" else DirectedProbes(world, policy, priorities, seed)
        found = []
        fit.advance(probe, PROBE_LIMIT, PROBE_LIMIT)
        for dose in DOSES:
            complete = [trial for trial in fit.trials if trial.start + len(trial.trace) <= dose]
            samples = tuple(records(complete, floor, fallback))
            checked, _ = matched_blocks(samples, actions) if samples else ((), 0)
            found.append(compatible_mapping(policy.models, checked, actions))
        if environment.blocked or environment.spent != PROBE_LIMIT:
            raise ValueError("directed probing violated its protected action or interaction budget")
        return found, getattr(probe, "changed", 0)
    finally:
        environment.close()


def case(family, draw):
    make = WORLDS[family]
    seed = f"directed-repair:{family}:{draw}"
    source = make(family, "stationary", 0, f"training:{seed}")
    try:
        floor, horizon = source.interface.fixed_retreat, source.interface.horizon
        learned = with_memory(source, f"learner:{seed}", FIT_LIMIT, AvailableMemoryFit, restore)
        if learned["spent"] != FIT_LIMIT or learned["blocked"]:
            raise ValueError("the matched source controller violated its budget")
        record = learned["records"].get(learned["initial"])
    finally:
        source.close()
    original = restore(record, horizon) if record is not None else None
    available = isinstance(original, DeadlineController) and isinstance(original.base, AvailableMemory)
    actions = tuple(map(int, original.base.actions)) if available else ()
    paths, priority_cost = old_paths(make, family, seed, record, actions) if available else ([], 0)
    gain = sum(value for _, value in paths)
    mass = np.asarray([sum(value for used, value in paths if action in used) for action in actions])
    weights = 1 + 9 * mass / max(float(mass.max()), 1e-12) if available else mass
    uniform = np.ones(len(actions))

    for regime in REGIMES:
        incumbent_outcome = None
        for arm in ARMS:
            mappings, rerouted = [(0, {}) for _ in DOSES], 0
            if available:
                priorities = weights if arm == "gain_information" else uniform
                mappings, rerouted = evidence(make, family, regime, seed, original.base, priorities, arm)
            shared, mapping = mappings[-1]
            if mapping or incumbent_outcome is None:
                approved, value, audit_cost = compare(make, family, regime, seed, floor, lambda: proposal(
                    record, horizon, mapping, "identified_decisions", available and len(mapping) == len(actions)))
                if not mapping:
                    incumbent_outcome = approved, value, audit_cost
            else:
                approved, value, audit_cost = incumbent_outcome
            measurements = {}
            for dose, (_, at_dose) in zip(DOSES, mappings, strict=True):
                covered = sum(value for used, value in paths if used <= at_dose.keys())
                measurements[f"identified_{dose}"] = len(at_dose)
                measurements[f"gain_coverage_{dose}"] = covered / gain if gain else 0.0
            yield dict(family=family, draw=draw, regime=regime, arm=arm, initial=record is not None,
                       availability=available, shared_blocks=shared, priority_cost=priority_cost,
                       probe_cost=PROBE_LIMIT if available else 0, rerouted=rerouted, approved=approved,
                       value=value, released=value if approved else floor, audit_cost=audit_cost, **measurements)


def study(family, shard, output):
    lock_live()
    lock_feedback()
    verify_available_feedback()
    draws = [row for draw in DRAWS[shard::SHARDS] for row in case(family, draw)]
    cells = []
    for mode in REGIMES:
        for arm in ARMS:
            group = [row for row in draws if (row["regime"], row["arm"]) == (mode, arm)]
            cells.append(dict(family=family, regime=mode, arm=arm, draws=len(group),
                              **{field: sum(row[field] for row in group)
                                 for field in ("initial", "availability", "approved")},
                              **{field: mean(row[field] for row in group) for field in group[0]
                                 if field.endswith(tuple(map(str, DOSES))) or field in (
                                     "shared_blocks", "priority_cost", "probe_cost", "rerouted", "value",
                                     "released", "audit_cost")}))
    output.mkdir(parents=True, exist_ok=True)
    write_csv(output / "draws.csv", draws)
    write_csv(output / "directed-repair.csv", cells)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--family", choices=WORLDS, required=True)
    parser.add_argument("--shard", choices=range(SHARDS), type=int, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    study(args.family, args.shard, args.output)
