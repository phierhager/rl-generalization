"""Measure repair from a shorter protected probe budget at an observed alarm."""

import argparse
from itertools import product
from pathlib import Path
from random import Random
from statistics import mean

import numpy as np

from confirmatory.study import write_csv
from online_study.learning import Controller, Representation
from wide_transfer.availability_rebind_development import compatible_mapping
from wide_transfer.availability_structure_development import WORLDS, matched_blocks
from wide_transfer.certified_available_feedback import AvailableMemory
from wide_transfer.certified_feedback_study import lock as lock_feedback
from wide_transfer.certified_marker_memory import MarkerMemoryFit
from wide_transfer.continual_evaluation import CHANGE_WINDOW, MIDDLE, RECOVERY, TOTAL
from wide_transfer.core import select
from wide_transfer.directed_repair_development import DirectedProbes
from wide_transfer.envelope_audit_development import normalized_audit
from wide_transfer.envelope_learner import DeadlineController
from wide_transfer.evidence_budget import BUDGET
from wide_transfer.live_partial_repair_development import RecordedTranslation, assess, monitored, restore_repair, uses_identified_repair
from wide_transfer.live_response_learner import ATTEMPT_OFFSET, deploy, save
from wide_transfer.live_response_study import lock as lock_live
from wide_transfer.observed_repair_development import SCREEN
from wide_transfer.panel import REGIMES
from wide_transfer.public_readout_development import expose_public
from wide_transfer.study import ticket_at
from wide_transfer.transport_learner import CheckedTrials, EnvelopeBreach
from wide_transfer.verify_available_feedback import verify_available_feedback
from wide_transfer.viability_discovery_development import records


DRAWS = range(1052600, 1052608)
SHARDS = 4
MODES = REGIMES[1:]
ARMS = ("ordinary_4096", "ordinary_1024", "information_1024", "information_2048")
NEW_ATTEMPT = 2 * ATTEMPT_OFFSET


def checkpoint(learned, incumbent):
    if not isinstance(incumbent, DeadlineController) or not isinstance(incumbent.base, AvailableMemory):
        return None
    for alarm in learned["alarms"]:
        if alarm["time"] < BUDGET.initial or alarm["stage"] == "audit":
            continue
        if alarm["reward_only"] or alarm["stage"] == "envelope":
            return None
        ends = [tick["end"] for tick in learned["tickets"] if tick["start"] <= alarm["time"] <= tick["end"]]
        return max(ends, default=alarm["time"])
    return None


def replay(world, seed, incumbent, arm):
    interface = world.interface
    horizon, floor = interface.horizon, interface.fixed_retreat
    start = world.spent
    limit = min(TOTAL, start + BUDGET.repair_total)
    end = min(start + int(arm.split("_")[-1]), limit - SCREEN - 4 * (horizon + 1) - 32)
    report = dict(records={}, tickets=[], alarms=[], cycles=[], probes=0, rerouted=0, identified=0, proof_time=None)
    if not interface.can_preserve_retreat or end - start < 2 * (horizon + 1):
        return report
    reference = Controller(Representation(), interface.fallback)
    base = incumbent.base
    actions = tuple(map(int, base.actions))
    explorer = MarkerMemoryFit(interface, f"rebind-probes:{seed}", floor, previous={}, archives={})
    probe = DirectedProbes(world, base, np.ones(len(actions)), seed) if arm.startswith("information") else world
    try:
        explorer.advance(probe, end, end - start)
        report["probes"] = world.spent - start
        report["rerouted"] = getattr(probe, "changed", 0)
        samples = tuple(records(explorer.trials, floor, interface.fallback))
        models, _ = matched_blocks(samples, actions) if samples else ((), 0)
        _, mapping = compatible_mapping(base.models, models, actions)
        report["identified"] = len(mapping)
        option = DeadlineController(RecordedTranslation(base, mapping)) if mapping else incumbent
        bank = {"incumbent": incumbent, "translated": option}
        choice, _ = select(world, bank, min(limit, world.spent + SCREEN))
        candidate = bank[choice]
        audit_end = min(limit, world.spent + BUDGET.renew)
        proof = normalized_audit(world.environment, candidate, reference, audit_end, NEW_ATTEMPT, 0.0)
        if proof["reason"] == "unverified_envelope" and proof["alarm"] is not None:
            raise EnvelopeBreach
        if proof["bound"] > 0:
            report["proof_time"] = world.spent
            deploy(world, candidate, proof, save(report, candidate), report, limit, None, NEW_ATTEMPT)
    except EnvelopeBreach:
        report["alarms"].append(dict(time=world.spent, stage="envelope"))
    if world.spent > limit or world.environment.blocked:
        raise ValueError("the repair replay exceeded its protected limits")
    return report


def case(family, mode, draw):
    make = WORLDS[family]
    seed = f"early-rebind:{family}:{draw}"
    change = Random(f"change:{seed}").randint(*CHANGE_WINDOW)
    source = make(family, mode, change, f"training:{seed}")
    try:
        learned = monitored(source, f"learner:{seed}", "identified_decisions")
        if learned["spent"] != TOTAL or learned["blocked"]:
            raise ValueError("the sealed source learner exceeded its protected limits")
        key = learned["initial"]
        horizon, floor = source.interface.horizon, source.interface.fixed_retreat
        record = learned["records"].get(key)
        incumbent = restore_repair(record, horizon) if record is not None else None
        origin = checkpoint(learned, incumbent)
    finally:
        source.close()

    for arm in ARMS:
        branch = dict(tickets=learned["tickets"], records=learned["records"], alarms=[], probes=0, rerouted=0,
                      identified=0, proof_time=None)
        if origin is not None and origin < change + RECOVERY:
            current = make(family, mode, change, f"replay:{seed}")
            try:
                if current.interface.features:
                    expose_public(current)
                current.spent = origin
                repaired = replay(CheckedTrials(current), f"repair:{seed}", restore_repair(record, horizon), arm)
                if repaired["probes"] or repaired["alarms"]:
                    branch = repaired
            finally:
                current.close()
        for lag in (MIDDLE, RECOVERY):
            cutoff = change + lag
            history = branch if origin is not None and origin <= cutoff else learned
            selected = ticket_at(history["tickets"], cutoff)
            deployed = history["records"].get(selected)
            proof_time = branch["proof_time"]
            yield dict(family=family, regime=mode, draw=draw, arm=arm, lag=lag, prior=key or "", alarm=origin,
                       before_edit=origin is not None and origin <= change, probes=branch["probes"], rerouted=branch["rerouted"],
                       identified=branch["identified"], proof_time=proof_time, fresh=proof_time is not None and proof_time <= cutoff,
                       active=selected is not None, translation=uses_identified_repair(deployed),
                       envelope_alarm=any(event["stage"] == "envelope" for event in branch["alarms"]),
                       released=assess(family, mode, seed, deployed, floor))


def study(family, shard, output):
    lock_live()
    lock_feedback()
    verify_available_feedback()
    outputs = [row for draw, mode in product(DRAWS[shard::SHARDS], MODES) for row in case(family, mode, draw)]
    cells = []
    for mode, lag, arm in product(MODES, (MIDDLE, RECOVERY), ARMS):
        group = [row for row in outputs if (row["regime"], row["lag"], row["arm"]) == (mode, lag, arm)]
        cells.append(dict(family=family, regime=mode, lag=lag, arm=arm, draws=len(group),
                          **{field: sum(row[field] for row in group) for field in
                             ("before_edit", "fresh", "active", "translation", "envelope_alarm")},
                          **{field: mean(row[field] for row in group) for field in ("probes", "rerouted", "identified", "released")}))
    output.mkdir(parents=True, exist_ok=True)
    write_csv(output / "draws.csv", outputs)
    write_csv(output / "early-rebind.csv", cells)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--family", choices=WORLDS, required=True)
    parser.add_argument("--shard", choices=range(SHARDS), type=int, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    study(args.family, args.shard, args.output)
