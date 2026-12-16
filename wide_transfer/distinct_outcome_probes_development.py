"""Test whether probes that reach different terminal observations expose goal edits."""

import argparse
from itertools import cycle
from pathlib import Path
from random import Random
from statistics import mean

import numpy as np

from confirmatory.study import write_csv
from online_study.experiment import identifier
from online_study.learning import Controller, Representation
from wide_transfer.availability_structure_development import FIT_LIMIT, WORLDS
from wide_transfer.certified_available_feedback import AvailableMemoryFit, restore
from wide_transfer.core import episode
from wide_transfer.live_success_memory_development import with_memory
from wide_transfer.paid_outcome_review import PayoffObserver
from wide_transfer.protected_monitor_development import EDIT, LAUNCH, TIMELY, PublicFeatures
from wide_transfer.public_readout_development import expose_public
from wide_transfer.sequential_ranks import SequentialRanks
from wide_transfer.terminal_reward_monitor_development import endpoint
from wide_transfer.transport_learner import CheckedTrials
from wide_transfer.verify_adaptive_structure import verify


ARMS = ("incumbent", "random_alternative", "distinct_alternative")
REGIMES = ("stationary", "dynamics", "objective", "observation", "actions")
DRAWS = range(1064200, 1064212)
ENGINEERING, SHARDS = 1064260, 4
PRIOR, CALIBRATE = 4096, 4096
MAX_CANDIDATES, MIN_CALIBRATION = 6, 8


def fit(make, family, seed):
    native = make(family, "stationary", 0, f"training:{seed}")
    ledger = PayoffObserver(native)
    try:
        learned = with_memory(native, f"learner:{seed}", FIT_LIMIT, AvailableMemoryFit, restore)
        if learned["spent"] != FIT_LIMIT or learned["blocked"]:
            raise ValueError("the diagnostic fit exceeded the protected budget or catalogue")
        incumbent = learned["initial"]
        bank = {}
        if incumbent is not None:
            initial = next(row for row in reversed(learned["cycles"]) if row["policy"] == incumbent and row["proof"]["bound"] > 0)
            others = tuple(initial.get("bank", {}).values())
            keys = tuple(dict.fromkeys((incumbent, *others)))[:MAX_CANDIDATES]
            bank = {key: learned["records"][key] for key in keys}
        return incumbent, bank, sum(p.reward < ledger.floor for p in ledger.paid)
    finally:
        native.close()


def probe(make, family, law, switch, seed, bank, budget):
    native = make(family, law, switch, seed)
    ledger = PayoffObserver(native)
    try:
        if native.interface.features:
            expose_public(native)
        world = CheckedTrials(native)
        horizon, fallback = world.interface.horizon, world.interface.fallback
        cap = horizon + 1
        reference = Controller(Representation(), fallback)
        policies = {key: restore(record, horizon) for key, record in bank.items()}
        rows, prefix = [], []
        attempts = count = budget // cap
        if policies:
            count -= count % len(policies)
        schedule = cycle(policies)
        for _ in range(count if policies else 0):
            key = next(schedule)
            trial = episode(world, budget, policies[key])
            last = endpoint(trial, horizon, fallback)
            used = any(action != fallback for _, action, _ in trial.trace)
            rows.append((world.spent, key, last, used))
            if world.spent <= switch:
                prefix.append((trial.start, world.spent, key, int(last.observation), last.payout))
        while world.spent < budget:
            episode(world, budget, reference)
        if world.spent != budget or native.blocked or len(rows) > attempts:
            raise ValueError("the objective probes exceeded the fixed interaction cap")
        return rows, identifier(prefix), sum(p.reward < ledger.floor for p in ledger.paid)
    finally:
        native.close()


def select_alternatives(keys, incumbent, data, seed):
    by_policy = {key: [(last.observation, used) for _, name, last, used in data if name == key] for key in keys}
    compatible = [key for key, rows in by_policy.items() if all(sum(used for _, used in rows[fold::2]) >= 2
                                                              for fold in (0, 1))]
    alternatives = [key for key in compatible if key != incumbent]
    if not alternatives or incumbent not in compatible:
        return None, None, False
    encoder = PublicFeatures([value for key in compatible for value, _ in by_policy[key]])
    centers = {}
    for key in compatible:
        embeddings = encoder([value for value, _ in by_policy[key]])
        centers[key] = np.asarray([embeddings[fold::2].mean(axis=0) for fold in (0, 1)])
    distances = {}
    for key in alternatives:
        differences = centers[key] - centers[incumbent]
        distances[key] = float(np.dot(*differences) / differences.shape[1])
    random = Random(f"random-probe:{seed}").choice(alternatives)
    selected = max(alternatives, key=distances.get)
    confirmed = distances[selected] > 0.
    return random, selected if confirmed else random, confirmed


def case(family, draw, modes):
    make = WORLDS[family]
    seed = f"distinguishing-terminal-probes:{family}:{draw}"
    incumbent, bank, fit_losses = fit(make, family, seed)
    prior, _, probe_losses = probe(make, family, "stationary", 0, f"selection:{seed}", bank, PRIOR)
    random, distinct, separated = select_alternatives(tuple(bank), incumbent, prior, seed)
    centers = {key: mean(last.payout for _, chosen, last, _ in prior if chosen == key) for key in bank
               if any(chosen == key for _, chosen, _, _ in prior)}
    switch = Random(f"diagnostic-edit:{seed}").randint(*EDIT)
    for arm, partner in zip(ARMS, (None, random, distinct), strict=True):
        keys = tuple(key for key in (incumbent, partner) if key in centers)
        policies = {key: bank[key] for key in keys}
        control, _, calibration_losses = probe(make, family, "stationary", 0, f"calibration:{seed}", policies, CALIBRATE)
        scores = {key: [abs(last.payout - centers[key]) for _, name, last, _ in control if name == key] for key in keys}
        calibrated = tuple(key for key in keys if len(scores[key]) >= MIN_CALIBRATION)
        prefix = None
        for law in modes:
            traces, digest, live_losses = probe(make, family, law, switch, f"monitor:{seed}", policies, LAUNCH)
            if prefix is None:
                prefix = digest
            if digest != prefix:
                raise ValueError("the protected probe streams changed before the registered edit")
            monitors = {key: SequentialRanks(f"outcome-rank:{seed}:{key}", scores[key]) for key in calibrated}
            alarm = origin = None
            for time, key, last, _ in traces:
                if key in monitors and monitors[key].observe(abs(last.payout - centers[key])) >= 20 * len(calibrated):
                    alarm, origin = time, key
                    break
            false = alarm is not None and (law == "stationary" or alarm <= switch)
            delay = alarm - switch if alarm is not None and not false else None
            yield dict(family=family, regime=law, arm=arm, draw=draw, incumbent=incumbent, alternate=partner,
                       bank=len(bank), separated=separated, scheduled=len(keys), calibrated=len(calibrated),
                       evidence=len(traces), alarm=alarm, delay=delay, false_alarm=false,
                       timely=delay is not None and delay <= TIMELY, from_alternate=origin is not None and origin == partner,
                       paid_losses=fit_losses + probe_losses + calibration_losses + live_losses, switch=switch)


def study(family, shard, output, smoke):
    verify()
    draws = (ENGINEERING,) if smoke else DRAWS[shard::SHARDS]
    modes = ("stationary", "objective") if smoke else REGIMES
    rows = [row for draw in draws for row in case(family, draw, modes)]
    output.mkdir(parents=True, exist_ok=True)
    write_csv(output / "draws.csv", rows)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--family", required=True, choices=WORLDS)
    parser.add_argument("--shard", required=True, type=int, choices=range(SHARDS))
    parser.add_argument("--output", required=True, type=Path)
    parser.add_argument("--smoke", action="store_true")
    study(**vars(parser.parse_args()))
