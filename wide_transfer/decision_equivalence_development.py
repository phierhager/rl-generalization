"""Test whether an ambiguous command can still give an identified safe continuation."""

import argparse
from itertools import product
from pathlib import Path
from random import Random
from statistics import mean

import numpy as np

from confirmatory.study import write_csv
from wide_transfer.availability_composition_development import eligible_commands
from wide_transfer.availability_rebind_development import (FIT_LIMIT, SelectedTranslation, compare,
                                                           compatible_mapping, new_evidence)
from wide_transfer.availability_structure_development import WORLDS
from wide_transfer.certified_available_feedback import AvailableMemory, AvailableMemoryFit, restore
from wide_transfer.certified_feedback_study import lock as lock_feedback
from wide_transfer.envelope_learner import DeadlineController
from wide_transfer.live_response_study import lock as lock_live
from wide_transfer.live_success_memory_development import with_memory
from wide_transfer.panel import REGIMES
from wide_transfer.spatial_permutation import perfect_matching
from wide_transfer.verify_available_feedback import verify_available_feedback


DRAWS = range(1051400, 1051408)
SHARDS = 4
ARMS = ("identified_only", "one_matching", "common_continuation", "current_eligibility")


def shared_matching(old_models, new_models, actions):
    new = {(block.start, block.stop): matching for block, matching in new_models}
    edges = np.ones((len(actions), len(actions)), dtype=bool)
    shared = 0
    for block, old in old_models:
        other = new.get((block.start, block.stop))
        if other is not None:
            shared += 1
            edges &= (old.allowed.astype(np.int16) @ other.allowed.T) > 0
    return perfect_matching(edges) if shared else None


class ContinuationChoice:
    def __init__(self, base, new_models, matching, seed):
        self.base, self.new_models, self.matching, self.seed = base, new_models, matching, seed
        self.actions = tuple(map(int, base.actions))
        self.index = {action: index for index, action in enumerate(self.actions)}
        self.representation, self.table, self.fallback = base.representation, base.table, base.fallback
        self.guards = {}
        self.steps = self.ambiguous = self.refused = 0
        self.columns = matching.allowed.sum(axis=0) if matching is not None else None

    def action(self, context, remaining, abort=False):
        self.guards.clear()
        desired = self.base.action(context, remaining, abort)
        if desired not in self.index:
            return self.fallback
        size = len(self.actions)
        observation = context[0]
        live = eligible_commands(self.new_models, observation, size)
        preferred = self.index[desired]
        if self.matching is not None:
            possible = self.matching.allowed
            before = eligible_commands(self.base.models, observation, size)
            live &= ~(possible & ~before[:, None]).any(axis=0)
            favored = live & possible[preferred]
            if favored.any():
                live = favored
            if live.any():
                live &= self.columns == self.columns[live].min()
        elif live[preferred]:
            live &= np.arange(size) == preferred
        if not live.any():
            self.refused += 1
            return self.fallback
        selected = int(Random(f"continuation:{self.seed}:{int(observation)}:{remaining}").choice(np.flatnonzero(live)))
        self.steps += 1
        if self.columns is not None and self.columns[selected] > 1:
            self.ambiguous += 1
        action = self.actions[selected]
        self.guards[context, action] = self.base.expected
        return action


def candidate(record, horizon, checked, matching, unique, seed, arm):
    if record is None:
        return None
    policy = restore(record, horizon)
    if arm == "current_eligibility" and checked:
        return DeadlineController(ContinuationChoice(policy.base, checked, None, seed))
    if matching is None:
        return policy
    if arm == "one_matching":
        actions = tuple(map(int, policy.base.actions))
        mapping = {old: actions[int(new)] for old, new in zip(actions, matching.indices, strict=True)}
        return DeadlineController(SelectedTranslation(policy.base, mapping))
    if arm == "common_continuation":
        return DeadlineController(ContinuationChoice(policy.base, checked, matching, seed))
    if arm == "identified_only" and unique:
        return DeadlineController(SelectedTranslation(policy.base, unique))
    return policy


def case(family, draw):
    make = WORLDS[family]
    seed = f"decision-equivalence:{family}:{draw}"
    source = make(family, "stationary", 0, f"training:{seed}")
    try:
        floor, horizon = source.interface.fixed_retreat, source.interface.horizon
        learned = with_memory(source, f"learner:{seed}", FIT_LIMIT, AvailableMemoryFit, restore)
        if learned["spent"] != FIT_LIMIT or learned["blocked"]:
            raise ValueError("the common learner violated the protected fit limits")
        record = learned["records"].get(learned["initial"])
    finally:
        source.close()
    original = restore(record, horizon) if record is not None else None
    available = isinstance(original, DeadlineController) and isinstance(original.base, AvailableMemory)
    for regime in REGIMES:
        checked, matching, unique = (), None, {}
        if available:
            actions = tuple(map(int, original.base.actions))
            checked = new_evidence(make, family, regime, seed, actions)
            matching = shared_matching(original.base.models, checked, actions)
            _, unique = compatible_mapping(original.base.models, checked, actions)
            if matching is not None:
                for index, action in enumerate(actions):
                    if matching.allowed[index].sum() == 1 and unique.get(action) != actions[matching.indices[index]]:
                        raise ValueError("the audited matching disagreed on an identified command")
        unchanged = None
        for arm in ARMS:
            checked_policy = []

            def construct():
                policy = candidate(record, horizon, checked, matching, unique, seed, arm)
                checked_policy.append(policy)
                return policy

            applies = bool(checked) if arm == "current_eligibility" else matching is not None
            if applies or unchanged is None:
                approved, value, audit_cost = compare(make, family, regime, seed, floor, construct)
                if not applies:
                    unchanged = approved, value, audit_cost
            else:
                approved, value, audit_cost = unchanged
            base = getattr(checked_policy[-1], "base", None) if checked_policy else None
            steps, ambiguous, refused = (base.steps, base.ambiguous, base.refused) if isinstance(base, ContinuationChoice) else (0, 0, 0)
            yield dict(family=family, regime=regime, arm=arm, draw=draw, initial=record is not None,
                       available=available, compatible=matching is not None, identified=len(unique),
                       approved=approved, value=value, released=value if approved else floor, audit_cost=audit_cost,
                       steps=steps, ambiguous=ambiguous, refused=refused)


def study(family, shard, output):
    lock_live()
    lock_feedback()
    verify_available_feedback()
    rows = [row for draw in DRAWS[shard::SHARDS] for row in case(family, draw)]
    cells = []
    for regime, arm in product(REGIMES, ARMS):
        group = [row for row in rows if (row["regime"], row["arm"]) == (regime, arm)]
        cells.append(dict(family=family, regime=regime, arm=arm, draws=len(group),
                          **{f: sum(row[f] for row in group) for f in ("initial", "available", "compatible", "approved")},
                          **{f: mean(row[f] for row in group) for f in
                             ("identified", "value", "released", "audit_cost", "steps", "ambiguous", "refused")}))
    output.mkdir(parents=True, exist_ok=True)
    write_csv(output / "draws.csv", rows)
    write_csv(output / "decision-equivalence.csv", cells)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--family", choices=WORLDS, required=True)
    parser.add_argument("--shard", choices=range(SHARDS), type=int, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    study(args.family, args.shard, args.output)
