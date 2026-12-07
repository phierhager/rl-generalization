"""Test whether feedback fitted to protected successes survives live checks and repair."""

import argparse
from dataclasses import replace
from functools import partial
from pathlib import Path
from random import Random
from statistics import mean

from confirmatory.study import write_csv
from online_study.learning import Controller, Representation
from wide_transfer.certified_success_memory import SuccessMemoryFit, restore
from wide_transfer.continual_evaluation import CHANGE_WINDOW, EARLY, RECOVERY, TOTAL
from wide_transfer.core import episode
from wide_transfer.evidence_budget import BUDGET
from wide_transfer.inventory_panel import FAMILY as INVENTORY, InventoryEpisodes
from wide_transfer.live_response_learner import (ARMS as MONITORS, ATTEMPT_OFFSET, Monitor, deploy, repair, run as sealed_run)
from wide_transfer.live_response_panel import LiveResponseEpisodes
from wide_transfer.live_response_study import lock
from wide_transfer.panel import REGIMES
from wide_transfer.protected_monitor_development import CALIBRATION_BATCHES, TRAIN_BATCHES, actions_to_probe
from wide_transfer.public_readout_development import expose_public
from wide_transfer.stochastic_decisions import run as replanning_run
from wide_transfer.study import exposures, ticket_at
from wide_transfer.transport_learner import CheckedTrials, EnvelopeBreach


WORLDS = {"bin_pack": LiveResponseEpisodes, "breakout": LiveResponseEpisodes, INVENTORY: InventoryEpisodes}
ARMS = ("sealed", "success_memory")
DRAWS = range(1042800, 1042806)
SHARDS = 3
RESETS = 32


def with_memory(environment, seed, budget, fit_type=SuccessMemoryFit, restore_policy=restore, monitor_arm=MONITORS[1]):
    interface = environment.interface
    actions = actions_to_probe(interface)
    train_end = BUDGET.initial - 5 * len(actions) * (TRAIN_BATCHES + CALIBRATION_BATCHES)
    minimum = BUDGET.fit + max(384, 6 * (interface.horizon + 1) + 2 * BUDGET.reference_trials)
    if (not interface.can_preserve_retreat or interface.horizon < 2 or not actions or train_end < minimum
        or budget <= BUDGET.initial or budget >= ATTEMPT_OFFSET):
        return sealed_run(environment, seed, budget, monitor_arm)

    if interface.features:
        expose_public(environment)
    factory = partial(fit_type, previous={}, archives={})
    learned = replanning_run(environment, seed, train_end, replace(BUDGET, initial=train_end), fit_factory=factory)
    key = learned["initial"]
    learned["probe_calibration"] = 0
    reference = Controller(Representation(), interface.fallback)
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
            policy = restore_policy(learned["records"][key], interface.horizon)
            attempt, event = deploy(world, policy, proof, key, learned, budget, monitor, ATTEMPT_OFFSET)
            if event is not None:
                repair(world, policy, monitor, seed, learned, budget, attempt, reference, event["reward_only"])
    except EnvelopeBreach:
        learned["alarms"].append(dict(time=environment.spent, reward_only=False, stage="envelope"))
    while environment.spent < budget:
        episode(environment, budget, reference)
    return dict(learned, spent=environment.spent, blocked=environment.blocked)


def memory(record):
    while record:
        if "success_memory" in record:
            return True
        record = record.get("deadline") or record.get("transport")
    return False


def assess(make, family, regime, seed, record):
    world = make(family, regime, 0, f"assessment:{seed}")
    try:
        if record is None:
            return world.interface.fixed_retreat
        if world.interface.features:
            expose_public(world)
        checked = CheckedTrials(world)
        policy = restore(record, world.interface.horizon)
        cap = world.interface.horizon + 1
        values = [episode(checked, checked.spent + cap, policy).returned for _ in range(RESETS)]
        if world.blocked:
            raise ValueError("an assessed policy left the protected command interface")
        return mean(values)
    finally:
        world.close()


def case(family, regime, draw):
    make = WORLDS[family]
    seed = f"live-success-memory:{family}:{draw}"
    switch = Random(f"edit:{seed}").randint(*CHANGE_WINDOW)
    cutoff = switch + RECOVERY
    for arm in ARMS:
        environment = make(family, regime, switch, f"training:{seed}")
        try:
            learned = (with_memory(environment, f"learner:{seed}", TOTAL) if arm == "success_memory"
                       else sealed_run(environment, f"learner:{seed}", TOTAL, MONITORS[1]))
            if learned["blocked"] or learned["spent"] != TOTAL:
                raise ValueError("live memory violated the protected interaction or action budget")
            floor = environment.interface.fixed_retreat
            judged = exposures(learned["tickets"], learned["initial"], regime, switch, cutoff, environment.mixed_start)
        finally:
            environment.close()

        first = learned["initial"]
        key = first if regime == "stationary" else ticket_at(learned["tickets"], cutoff)
        record = learned["records"].get(key)
        initial_payout = assess(make, family, "stationary", seed, learned["records"].get(first))
        payout = assess(make, family, regime, seed, record) if regime != "stationary" else initial_payout
        breach = any(e["stage"] == "envelope" and e["time"] <= cutoff for e in learned["alarms"])
        yield dict(family=family, regime=regime, draw=draw, arm=arm, first=first is not None,
                   first_memory=memory(learned["records"].get(first)), active=key is not None, memory_live=memory(record),
                   memory_offered=any("success_memory" in c.get("bank", {}) for c in learned["cycles"]),
                   pulse=any(e["stage"] == "pulse" and switch < e["time"] <= switch + EARLY for e in learned["alarms"]),
                   repaired=any(c.get("bank") and switch <= c["start"] <= c["finish"] <= cutoff and c["proof"]["bound"] > 0
                                for c in learned["cycles"]), exposed=bool(judged), risky=bool(judged and (breach or payout < floor)),
                   initial_return=initial_payout, released=payout, calibration_cost=learned["probe_calibration"])


def study(family, shard, output):
    lock()
    rows = [row for draw in DRAWS[shard::SHARDS] for regime in REGIMES for row in case(family, regime, draw)]
    output.mkdir(parents=True, exist_ok=True)
    write_csv(output / "draws.csv", rows)
    cells = []
    for regime in REGIMES:
        for arm in ARMS:
            group = [r for r in rows if (r["regime"], r["arm"]) == (regime, arm)]
            cells.append(dict(family=family, regime=regime, arm=arm, draws=len(group),
                              **{field: sum(r[field] for r in group) for field in
                                 ("first", "first_memory", "active", "memory_live", "memory_offered", "pulse", "repaired", "exposed", "risky")},
                              **{field: mean(r[field] for r in group) for field in ("calibration_cost", "initial_return", "released")}))
    write_csv(output / "live-success-memory.csv", cells)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--family", choices=WORLDS, required=True)
    parser.add_argument("--shard", choices=range(SHARDS), type=int, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    study(args.family, args.shard, args.output)
