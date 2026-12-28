"""Compare exact outcome guards with controls tied to the next executed decision."""

import argparse
from dataclasses import dataclass
from itertools import product
from pathlib import Path
from statistics import mean

from confirmatory.study import write_csv
from online_study.learning import Controller, Representation
from wide_transfer.certified_feedback_panel import FeedbackEpisodes
from wide_transfer.certified_feedback_study import lock as lock_feedback
from wide_transfer.certified_marker_memory import MarkerMemoryFit, restore as restore_feedback
from wide_transfer.core import episode
from wide_transfer.envelope_audit_development import normalized_audit
from wide_transfer.envelope_learner import DeadlineController
from wide_transfer.evidence_budget import BUDGET
from wide_transfer.history_development import Anchored
from wide_transfer.live_response_learner import ARMS as MONITORS, restore, run
from wide_transfer.live_response_panel import LiveResponseEpisodes
from wide_transfer.live_response_study import lock as lock_live
from wide_transfer.live_success_memory_development import with_memory
from wide_transfer.panel import REGIMES
from wide_transfer.public_readout_development import expose_public
from wide_transfer.resource_panel import ResourceEpisodes
from wide_transfer.transport_learner import CheckedTrials
from wide_transfer.typed_portfolio import ContextController


WORLDS = {"breakout": LiveResponseEpisodes, "space_invaders": FeedbackEpisodes, "job_shop": ResourceEpisodes,
          "search_and_rescue": FeedbackEpisodes}
ARMS = ("exact", "next_decision", "payout")
DRAWS = range(1049700, 1049708)
SHARDS = 4
FIT_LIMIT = BUDGET.initial + 1
AUDIT_LIMIT = 4096
ASSESS = 32


@dataclass(frozen=True, eq=False)
class Check:
    parent: object
    expected: tuple
    context: tuple
    command: int
    remaining: int

    def __getitem__(self, index):
        return self.expected[index]

    def __eq__(self, actual):
        wanted, gain, cost = self.expected
        received, payout, observed_cost = actual
        if gain != payout or cost != observed_cost:
            self.parent.changed_payout += 1
            return False
        if wanted == received:
            return True
        self.parent.changed_successor += 1
        same_choice = False
        if self.parent.arm == "next_decision":
            same_choice = self.remaining == 2
            if not same_choice:
                policy = self.parent.base
                expected = policy.representation.advance(self.context, self.command, wanted)
                observed = policy.representation.advance(self.context, self.command, received)
                same_choice = policy.action(expected, self.remaining - 1) == policy.action(observed, self.remaining - 1)
        acceptable = self.parent.arm == "payout" or same_choice
        self.parent.continued += acceptable
        return acceptable


class Guard:
    def __init__(self, base, arm):
        self.base, self.arm = base, arm
        self.fallback, self.representation, self.table = base.fallback, base.representation, base.table
        self.guards = {}
        self.changed_payout = self.changed_successor = self.continued = 0

    def action(self, context, remaining, abort=False):
        command = self.base.action(context, remaining, abort)
        self.guards.clear()
        expected = self.base.guards.get((context, command))
        if type(expected) is tuple and len(expected) == 3:
            self.guards[context, command] = Check(self, expected, context, command, remaining)
        elif expected is not None:
            self.guards[context, command] = expected
        return command


def guarded(record, horizon, restore_policy, arm):
    candidate = restore_policy(record, horizon)
    if not isinstance(candidate, DeadlineController):
        return candidate, False
    base = candidate.base
    if type(base) in (Controller, ContextController) and type(base.representation) in (Representation, Anchored):
        return DeadlineController(Guard(base, arm)), True
    return candidate, False


def new_world(family, mode, seed):
    world = WORLDS[family](family, mode, 0, seed)
    if world.interface.features:
        expose_public(world)
    return world


def compare(family, mode, seed, record, restore_policy, arm, floor):
    if record is None:
        return dict(eligible=False, approved=False, steps=0, value=floor, released=floor, alarm=0,
                    changed_payout=0, changed_successor=0, continued=0)
    audit_world = new_world(family, mode, f"audit:{seed}")
    try:
        horizon, fallback = audit_world.interface.horizon, audit_world.interface.fallback
        policy, eligible = guarded(record, horizon, restore_policy, arm)
        reference = Controller(Representation(), fallback)
        proof = normalized_audit(audit_world, policy, reference, AUDIT_LIMIT, 1, 0.0)
        approved = proof["bound"] > 0
        spent = audit_world.spent
        if audit_world.blocked or spent > AUDIT_LIMIT or proof["reason"] == "unverified_envelope":
            raise ValueError("the decision guard audit violated the outcome floor or action catalogue")
    finally:
        audit_world.close()

    policy, _ = guarded(record, horizon, restore_policy, arm)
    values, alarms = [], 0
    for index in range(ASSESS):
        source = new_world(family, mode, f"assessment:{seed}:{index}")
        try:
            trial = episode(CheckedTrials(source), horizon + 1, policy)
            if source.blocked:
                raise ValueError("the assessed decision guard exceeded the native command catalogue")
            values.append(trial.returned)
            alarms += trial.alarm is not None
        finally:
            source.close()
    value = mean(values)
    return dict(eligible=eligible, approved=approved, steps=spent, value=value, released=value if approved else floor,
                alarm=alarms, changed_payout=policy.base.changed_payout if eligible else 0,
                changed_successor=policy.base.changed_successor if eligible else 0,
                continued=policy.base.continued if eligible else 0)


def case(family, draw):
    make = WORLDS[family]
    feedback = make is FeedbackEpisodes
    restore_policy = restore_feedback if feedback else restore
    seed = f"decision-guard:{family}:{draw}"
    training = make(family, "stationary", 0, f"training:{seed}")
    try:
        floor = training.interface.fixed_retreat
        if feedback:
            learned = with_memory(training, f"learner:{seed}", FIT_LIMIT, MarkerMemoryFit, restore_feedback)
        else:
            learned = run(training, f"learner:{seed}", FIT_LIMIT, MONITORS[1])
        if learned["spent"] != FIT_LIMIT or learned["blocked"]:
            raise ValueError("the shared policy fit violated its charged interaction or command cap")
        key = learned["initial"]
        record = learned["records"].get(key)
    finally:
        training.close()
    for mode, arm in product(REGIMES, ARMS):
        yield dict(family=family, draw=draw, regime=mode, arm=arm, initial=key or "",
                   **compare(family, mode, seed, record, restore_policy, arm, floor))


def study(family, shard, output):
    lock_live()
    lock_feedback()
    rows = [row for draw in DRAWS[shard::SHARDS] for row in case(family, draw)]
    cells = []
    for mode, arm in product(REGIMES, ARMS):
        group = [row for row in rows if (row["regime"], row["arm"]) == (mode, arm)]
        cells.append(dict(family=family, regime=mode, arm=arm, draws=len(group),
                          **{key: sum(row[key] for row in group) for key in
                             ("eligible", "approved", "alarm", "changed_payout", "changed_successor", "continued")},
                          **{key: mean(row[key] for row in group) for key in ("steps", "value", "released")}))
    output.mkdir(parents=True, exist_ok=True)
    write_csv(output / "draws.csv", rows)
    write_csv(output / "decision-guard.csv", cells)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--family", choices=WORLDS, required=True)
    parser.add_argument("--shard", choices=range(SHARDS), type=int, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    study(args.family, args.shard, args.output)
