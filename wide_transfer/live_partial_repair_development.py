"""Repair identifiable command meanings after a live alarm without moving the audit threshold."""

import argparse
from dataclasses import replace
from functools import partial
from itertools import product
from pathlib import Path
from random import Random
from statistics import mean

from confirmatory.study import write_csv
from online_study.experiment import identifier
from online_study.learning import Controller, Representation
from wide_transfer.availability_rebind_development import SelectedTranslation, compatible_mapping
from wide_transfer.availability_structure_development import WORLDS, matched_blocks
from wide_transfer.certified_available_feedback import AvailableMemory, AvailableMemoryFit, restore
from wide_transfer.certified_feedback_study import lock as lock_feedback
from wide_transfer.certified_marker_memory import MarkerMemoryFit
from wide_transfer.continual_evaluation import CHANGE_WINDOW, EARLY, RECOVERY, TOTAL
from wide_transfer.core import episode, select
from wide_transfer.envelope_audit_development import normalized_audit
from wide_transfer.envelope_learner import DeadlineController
from wide_transfer.evidence_budget import BUDGET
from wide_transfer.live_response_evaluation import ASSESSMENT_RESETS
from wide_transfer.live_response_learner import ARMS as MONITORS
from wide_transfer.live_response_learner import ATTEMPT_OFFSET, Monitor, deploy, repair, run, save
from wide_transfer.live_response_study import lock as lock_live
from wide_transfer.observed_repair_development import REPAIR_BATCHES, SCREEN
from wide_transfer.panel import REGIMES
from wide_transfer.protected_monitor_development import CALIBRATION_BATCHES, TRAIN_BATCHES, actions_to_probe
from wide_transfer.public_readout_development import expose_public
from wide_transfer.stochastic_decisions import run as fit_and_audit
from wide_transfer.study import exposures, ticket_at
from wide_transfer.transport_learner import CheckedTrials, EnvelopeBreach
from wide_transfer.verify_available_feedback import verify_available_feedback
from wide_transfer.viability_discovery_development import public, records


DRAWS = range(1051000, 1051008)
SHARDS = 4
ARMS = ("matched_pulse", "identified_decisions")
PROBE_LIMIT = 4096


class RecordedTranslation(SelectedTranslation):
    def record(self):
        return dict(super().record(), identified_transport=True)


def restore_repair(record, horizon):
    if "deadline" in record:
        return DeadlineController(restore_repair(record["deadline"], horizon))
    if record.get("identified_transport"):
        return RecordedTranslation(restore_repair(record["transport"], horizon), dict(record["mapping"]))
    return restore(record, horizon)


def uses_identified_repair(record):
    while record:
        if record.get("identified_transport"):
            return True
        record = record.get("deadline") or record.get("transport")
    return False


def repair_with_context(world, incumbent, monitor, seed, learned, budget, attempt, reference, reward_only, arm):
    start = world.spent
    limit = min(budget, start + BUDGET.repair_total)
    horizon = world.interface.horizon
    context_limit = min(start + PROBE_LIMIT, limit - REPAIR_BATCHES * monitor.cap - SCREEN - horizon - 129)
    base = incumbent.base
    if reward_only or not isinstance(base, AvailableMemory) or context_limit - start < BUDGET.repair_fit:
        repair(world, incumbent, monitor, seed, learned, budget, attempt, reference, reward_only)
        return

    interface = world.interface
    actions = tuple(map(int, base.actions))
    fit = MarkerMemoryFit(interface, f"context-repair:{seed}", interface.fixed_retreat, previous={}, archives={})
    fit.advance(world, context_limit, context_limit - start)
    probe_interactions = world.spent - start
    samples = tuple(records(fit.trials, interface.fixed_retreat, interface.fallback))
    checked_models, _ = matched_blocks(samples, actions) if samples else ((), 0)
    shared, mapping = compatible_mapping(base.models, checked_models, actions)
    translated = monitor.translate(world, incumbent, seed, limit - horizon - 9 - SCREEN)
    option = translated if translated is not None else incumbent
    if arm == "identified_decisions" and mapping:
        option = DeadlineController(RecordedTranslation(base, mapping))
    proposals = {"incumbent": incumbent, "transport": option}
    choice, scores = select(world, proposals, min(limit, world.spent + SCREEN))
    candidate = proposals[choice]
    proof = normalized_audit(world.environment, candidate, reference, min(limit, world.spent + BUDGET.renew), attempt + 1, 0.0)
    if proof["reason"] == "unverified_envelope" and proof["alarm"] is not None:
        raise EnvelopeBreach
    key = save(learned, candidate)
    learned["cycles"].append(dict(start=start, finish=world.spent, policy=key, selected=choice,
                                  bank={name: save(learned, other) for name, other in proposals.items()},
                                  proof=proof, screen=scores, shared_blocks=shared, identified=len(mapping),
                                  probe_interactions=probe_interactions, fit_interactions=probe_interactions,
                                  goals=sum(trial.returned > interface.fixed_retreat for trial in fit.trials),
                                  states=len(fit.explore.compact.states), retained=0, forecast=None))
    if proof["bound"] > 0:
        deploy(world, candidate, proof, key, learned, budget, None, attempt + 1)


def monitored(environment, seed, arm, monitor_arm=MONITORS[1]):
    interface = environment.interface
    actions = actions_to_probe(interface)
    train_end = BUDGET.initial - 5 * len(actions) * (TRAIN_BATCHES + CALIBRATION_BATCHES)
    minimum = BUDGET.fit + max(384, 6 * (interface.horizon + 1) + 2 * BUDGET.reference_trials)
    if not interface.can_preserve_retreat or interface.horizon < 2 or not actions or train_end < minimum:
        return dict(run(environment, seed, TOTAL, monitor_arm), common_prefix=None)

    if interface.features:
        expose_public(environment)
    factory = partial(AvailableMemoryFit, previous={}, archives={})
    learned = fit_and_audit(environment, seed, train_end, replace(BUDGET, initial=train_end), fit_factory=factory)
    learned["probe_calibration"] = 0
    key = learned["initial"]
    reference = Controller(Representation(), interface.fallback)
    common_prefix = None
    breach = any(event["stage"] == "envelope" for event in learned["alarms"])
    try:
        if key is not None and not breach:
            world = CheckedTrials(environment)
            monitor = Monitor.fit(world, seed, monitor_arm)
            learned["probe_calibration"] = world.spent - train_end
            while world.spent < BUDGET.initial:
                episode(world, BUDGET.initial, reference)
            proof = next(cycle["proof"] for cycle in reversed(learned["cycles"])
                         if cycle["policy"] == key and cycle["proof"]["bound"] > 0)
            policy = restore(learned["records"][key], interface.horizon)
            attempt, event = deploy(world, policy, proof, key, learned, TOTAL, monitor, ATTEMPT_OFFSET)
            common_prefix = identifier(learned)
            if event is not None:
                repair_with_context(world, policy, monitor, seed, learned, TOTAL, attempt, reference, event["reward_only"], arm)
    except EnvelopeBreach:
        learned["alarms"].append(dict(time=environment.spent, reward_only=False, stage="envelope"))
    while environment.spent < TOTAL:
        episode(environment, TOTAL, reference)
    return dict(learned, spent=environment.spent, blocked=environment.blocked, common_prefix=common_prefix)


def assess(family, mode, seed, record, floor):
    if record is None:
        return floor
    environment = public(WORLDS[family], family, mode, f"assessment:{seed}")
    try:
        world = CheckedTrials(environment)
        horizon = world.interface.horizon
        cap = horizon + 1
        policy = restore_repair(record, horizon)
        returns = [episode(world, world.spent + cap, policy).returned for _ in range(ASSESSMENT_RESETS)]
        if environment.blocked:
            raise ValueError("the action repair left the registered command catalogue")
        return mean(returns)
    finally:
        environment.close()


def case(family, regime, draw):
    seed = f"live-partial-repair:{family}:{draw}"
    change = Random(f"change:{seed}").randint(*CHANGE_WINDOW)
    cutoff = change + RECOVERY
    arms = []
    for arm in ARMS:
        source = WORLDS[family](family, regime, change, f"training:{seed}")
        try:
            learned = monitored(source, f"learner:{seed}", arm)
            floor, mixed = source.interface.fixed_retreat, source.mixed_start
            if learned["spent"] != TOTAL or learned["blocked"]:
                raise ValueError("the matched live repair exceeded the interaction or action budget")
        finally:
            source.close()
        key = learned["initial"] if regime == "stationary" else ticket_at(learned["tickets"], cutoff)
        record = learned["records"].get(key)
        before = ticket_at(learned["tickets"], change - 1)
        tests = exposures(learned["tickets"], learned["initial"], regime, change, cutoff, mixed)
        early_alarm = any(change < event["time"] <= change + EARLY for event in learned["alarms"])
        breach = any(event["stage"] == "envelope" and event["time"] <= cutoff for event in learned["alarms"])
        repairs = [cycle for cycle in learned["cycles"] if "identified" in cycle and cycle["finish"] <= cutoff]
        arms.append(dict(family=family, regime=regime, draw=draw, arm=arm, initial=learned["initial"] or "",
                         common_prefix=learned["common_prefix"] or "", before_change=bool(before), early_alarm=early_alarm,
                         repair_probes=sum(cycle["probe_interactions"] for cycle in repairs),
                         identified=max((cycle["identified"] for cycle in repairs), default=0),
                         recertified=any(cycle["proof"]["bound"] > 0 for cycle in repairs), active=key is not None,
                         partial_live=uses_identified_repair(record),
                         potential_harm=bool(tests and (breach or any("deadline" not in learned["records"][which]
                                                                      for which, _, _ in tests))),
                         released=assess(family, regime, seed, record, floor)))
    if len({(row["initial"], row["common_prefix"]) for row in arms}) != 1:
        raise ValueError("matched arms diverged before the repair intervention")
    return arms


def study(family, shard, output):
    lock_live()
    lock_feedback()
    verify_available_feedback()
    rows = [row for draw, mode in product(DRAWS[shard::SHARDS], REGIMES) for row in case(family, mode, draw)]
    cells = []
    for mode, arm in product(REGIMES, ARMS):
        group = [row for row in rows if (row["regime"], row["arm"]) == (mode, arm)]
        cells.append(dict(family=family, regime=mode, arm=arm, draws=len(group),
                          **{key: sum(row[key] for row in group) for key in
                             ("before_change", "early_alarm", "recertified", "active", "partial_live", "potential_harm")},
                          **{key: mean(row[key] for row in group) for key in ("repair_probes", "identified", "released")}))
    output.mkdir(parents=True, exist_ok=True)
    write_csv(output / "draws.csv", rows)
    write_csv(output / "live-partial-repair.csv", cells)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--family", choices=WORLDS, required=True)
    parser.add_argument("--shard", choices=range(SHARDS), type=int, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    study(args.family, args.shard, args.output)
