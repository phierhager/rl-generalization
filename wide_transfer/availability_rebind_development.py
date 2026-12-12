"""Test whether shared command eligibility can identify a usable post-change translation."""

import argparse
from itertools import product
from pathlib import Path
from statistics import mean

import numpy as np

from confirmatory.study import write_csv
from online_study.learning import Controller, Representation
from wide_transfer.availability_structure_development import WORLDS, matched_blocks
from wide_transfer.certified_available_feedback import AvailableMemory, AvailableMemoryFit, restore
from wide_transfer.certified_feedback_study import lock as lock_feedback
from wide_transfer.certified_marker_memory import MarkerMemoryFit
from wide_transfer.core import episode
from wide_transfer.envelope_audit_development import normalized_audit
from wide_transfer.envelope_learner import DeadlineController
from wide_transfer.evidence_budget import BUDGET
from wide_transfer.live_response_evaluation import ASSESSMENT_RESETS
from wide_transfer.live_response_learner import LiveTranslation
from wide_transfer.live_response_study import lock as lock_live
from wide_transfer.live_success_memory_development import with_memory
from wide_transfer.panel import REGIMES
from wide_transfer.spatial_permutation import perfect_matching
from wide_transfer.transport_learner import CheckedTrials
from wide_transfer.viability_discovery_development import public, records


DRAWS = range(1050600, 1050608)
SHARDS = 4
FIT_LIMIT = BUDGET.initial + 1
PROBE_LIMIT = 4096
AUDIT_LIMIT = 4096
ARMS = ("incumbent", "eligible_rebind", "identified_decisions", "rotated_rebind")


def compatible_mapping(old_models, new_models, actions):
    new = {(block.start, block.stop): match for block, match in new_models}
    constraints = np.ones((len(actions), len(actions)), dtype=bool)
    shared = 0
    for block, old in old_models:
        other = new.get((block.start, block.stop))
        if other is not None:
            shared += 1
            constraints &= (old.allowed.astype(int) @ other.allowed.T) > 0
    matching = perfect_matching(constraints) if shared else None
    if matching is None:
        return shared, {}
    return shared, {old: actions[int(index)] for old, index, choices in
                    zip(actions, matching.indices, matching.allowed, strict=True) if int(choices.sum()) == 1}


class SelectedTranslation(LiveTranslation):
    def action(self, context, remaining, abort=False):
        command = self.base.action(context, remaining, abort)
        self.guards.clear()
        if command not in self.mapping:
            return self.fallback
        translated = self.mapping[command]
        expected = self.base.guards.get((context, command))
        if expected is not None:
            self.guards[context, translated] = expected
        return translated


def proposal(record, horizon, mapping, arm, complete):
    if record is None:
        return None
    policy = restore(record, horizon)
    if arm == "identified_decisions" and mapping:
        return DeadlineController(SelectedTranslation(policy.base, mapping))
    if arm != "incumbent" and complete:
        commands = tuple(mapping.values())
        translation = mapping if arm != "rotated_rebind" else dict(zip(mapping, (*commands[1:], commands[0]), strict=True))
        return DeadlineController(LiveTranslation(policy.base, translation))
    return policy


def new_evidence(make, family, regime, seed, actions):
    environment = public(make, family, regime, f"probes:{seed}")
    try:
        world = CheckedTrials(environment)
        floor, fallback = world.interface.fixed_retreat, world.interface.fallback
        fit = MarkerMemoryFit(world.interface, f"probe-fit:{seed}", floor, previous={}, archives={})
        fit.advance(world, PROBE_LIMIT, PROBE_LIMIT)
        samples = tuple(records(fit.trials, floor, fallback))
        models, _ = matched_blocks(samples, actions) if samples else ((), 0)
        if environment.blocked or environment.spent != PROBE_LIMIT:
            raise ValueError("the matched translation probes violated their protected limits")
        return models
    finally:
        environment.close()


def compare(make, family, regime, seed, floor, construct):
    policy = construct()
    if policy is None:
        return False, floor, 0
    world = public(make, family, regime, f"audit:{seed}")
    try:
        reference = Controller(Representation(), world.interface.fallback)
        audit = normalized_audit(world, policy, reference, AUDIT_LIMIT, 1, 0.0)
        if world.blocked or world.spent > AUDIT_LIMIT or audit["reason"] == "unverified_envelope":
            raise ValueError("the rebound policy exceeded the registered audit limits")
        cost = world.spent
    finally:
        world.close()
    approved = audit["bound"] > 0
    world = public(make, family, regime, f"assessment:{seed}")
    try:
        trial = CheckedTrials(world)
        cap = trial.interface.horizon + 1
        policy = construct()
        returns = [episode(trial, trial.spent + cap, policy).returned for _ in range(ASSESSMENT_RESETS)]
        if world.blocked:
            raise ValueError("the assessed rebound policy exceeded its command catalogue")
    finally:
        world.close()
    return approved, mean(returns), cost


def case(family, draw):
    make = WORLDS[family]
    seed = f"availability-rebind:{family}:{draw}"
    source = make(family, "stationary", 0, f"training:{seed}")
    try:
        floor, horizon = source.interface.fixed_retreat, source.interface.horizon
        learned = with_memory(source, f"learner:{seed}", FIT_LIMIT, AvailableMemoryFit, restore)
        if learned["spent"] != FIT_LIMIT or learned["blocked"]:
            raise ValueError("the fitted source controller violated its budget")
        record = learned["records"].get(learned["initial"])
    finally:
        source.close()
    original = restore(record, horizon) if record is not None else None
    available = isinstance(original, DeadlineController) and isinstance(original.base, AvailableMemory)
    actions = tuple(map(int, original.base.actions)) if available else ()
    for regime in REGIMES:
        shared, mapping = 0, {}
        if available:
            current = new_evidence(make, family, regime, seed, actions)
            shared, mapping = compatible_mapping(original.base.models, current, actions)
        complete = available and len(mapping) == len(actions)
        for arm in ARMS:
            def construct():
                return proposal(record, horizon, mapping, arm, complete)

            approved, value, cost = compare(make, family, regime, seed, floor, construct)
            yield dict(family=family, regime=regime, draw=draw, arm=arm, initial=record is not None,
                       availability=available, shared_blocks=shared, mapping=complete, identified=len(mapping),
                       identities=sum(old == new for old, new in mapping.items()),
                       approved=approved, value=value, released=value if approved else floor, audit_cost=cost)


def study(family, shard, output):
    lock_live()
    lock_feedback()
    rows = [row for draw in DRAWS[shard::SHARDS] for row in case(family, draw)]
    cells = []
    for mode, arm in product(REGIMES, ARMS):
        group = [row for row in rows if (row["regime"], row["arm"]) == (mode, arm)]
        cells.append(dict(family=family, regime=mode, arm=arm, draws=len(group),
                          **{field:sum(row[field] for row in group)
                             for field in ("initial", "availability", "mapping", "approved")},
                          **{field:mean(row[field] for row in group)
                             for field in ("shared_blocks", "identified", "identities", "value", "released", "audit_cost")}))
    output.mkdir(parents=True, exist_ok=True)
    write_csv(output / "draws.csv", rows)
    write_csv(output / "availability-rebind.csv", cells)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--family", choices=WORLDS, required=True)
    parser.add_argument("--shard", choices=range(SHARDS), type=int, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    study(args.family, args.shard, args.output)
