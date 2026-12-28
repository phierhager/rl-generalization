"""Try fresh protected search after the monitored learner exhausts its repair."""

import argparse
from itertools import product
from pathlib import Path
from random import Random
from statistics import mean

from confirmatory.study import write_csv
from online_study.learning import Controller, Representation
from wide_transfer.availability_structure_development import WORLDS
from wide_transfer.certified_available_feedback import AvailableMemoryFit
from wide_transfer.certified_feedback_study import lock as lock_feedback
from wide_transfer.continual_evaluation import CHANGE_WINDOW, RECOVERY, TOTAL
from wide_transfer.core import episode, select
from wide_transfer.envelope_audit_development import normalized_audit
from wide_transfer.envelope_learner import DeadlineController
from wide_transfer.evidence_budget import BUDGET
from wide_transfer.live_partial_repair_development import assess, monitored, restore_repair
from wide_transfer.live_response_learner import ATTEMPT_OFFSET, deploy, save
from wide_transfer.live_response_study import lock as lock_live
from wide_transfer.panel import REGIMES
from wide_transfer.protected_monitor_development import CALIBRATION_BATCHES, TRAIN_BATCHES, actions_to_probe
from wide_transfer.public_readout_development import expose_public
from wide_transfer.structured_decisions import build_bank, learn_trial
from wide_transfer.study import ticket_at
from wide_transfer.transport_learner import CheckedTrials, EnvelopeBreach
from wide_transfer.verify_available_feedback import verify_available_feedback


DRAWS = range(1051300, 1051308)
SHARDS = 4
MODES = REGIMES[1:]
ARMS = ("registered", "fresh_search", "incumbent_probes")
EARLY_PROBES = 1024
FIT_WINDOW = 4096
SCREEN_WINDOW = 1024
NEW_ATTEMPT = 2 * ATTEMPT_OFFSET


def abandonment(learned, interface):
    reserve = 5 * len(actions_to_probe(interface)) * (TRAIN_BATCHES + CALIBRATION_BATCHES)
    minimum = BUDGET.fit + max(384, 6 * (interface.horizon + 1) + 2 * BUDGET.reference_trials)
    if not reserve or BUDGET.initial - reserve < minimum or not interface.can_preserve_retreat or interface.horizon < 2:
        return None
    alarms = learned["alarms"]

    def checked(time, incumbent):
        return (time, incumbent) if not any(event["stage"] == "envelope" and event["time"] <= time for event in alarms) else None

    initial = learned["initial"]
    if initial is None:
        return checked(BUDGET.initial, None)
    if learned["common_prefix"] is None:
        return None
    event = next((event for event in alarms if event["time"] >= BUDGET.initial and event["stage"] != "audit"), None)
    if event is None or event["stage"] == "envelope":
        return None
    repair = next((cycle for cycle in learned["cycles"] if cycle.get("bank") and cycle["start"] >= event["time"]), None)
    if repair is not None:
        if repair["proof"]["bound"] <= 0:
            return checked(repair["finish"], initial)
        event = next((entry for entry in alarms if entry is not event and entry["time"] >= repair["finish"]), None)
        if event is None:
            return None
        initial = repair["policy"]
    time = max((ticket["end"] for ticket in learned["tickets"] if ticket["start"] <= event["time"] <= ticket["end"]),
               default=event["time"])
    return checked(time, initial)


def search(environment, seed, incumbent_record, use_incumbent):
    if environment.interface.features:
        expose_public(environment)
    world = CheckedTrials(environment)
    interface = world.interface
    start, horizon = world.spent, interface.horizon
    limit = min(TOTAL, start + BUDGET.repair_total)
    cap = horizon + 1
    fit_end = min(start + FIT_WINDOW, limit - 4 * cap - 32)
    common_end = min(start + EARLY_PROBES, fit_end)
    result = dict(records={}, tickets=[], alarms=[], cycles=[], ran=False, fit_rewards=0, warm_rewards=0, proof_time=None)
    if not interface.can_preserve_retreat or fit_end - start < 2 * cap:
        return result
    result["ran"] = True
    fit = AvailableMemoryFit(interface, f"fit:{seed}", interface.fixed_retreat, previous={}, archives={})
    reference = Controller(Representation(), interface.fallback)
    fallback = DeadlineController(reference)
    archive = restore_repair(incumbent_record, horizon) if incumbent_record is not None else None
    try:
        if use_incumbent and archive is not None:
            # Train on paid outcomes sampled in the new live episode stream.
            fit.first_interaction = start
            while world.spent + cap <= common_end:
                trial = episode(world, common_end, archive)
                learn_trial(fit, trial, interface.fallback)
                result["warm_rewards"] += trial.returned > interface.fixed_retreat
        fit.advance(world, fit_end, fit_end - world.spent)
        result["fit_rewards"] = sum(trial.returned > interface.fixed_retreat for trial in fit.trials)
        choices = build_bank(fit)
        choices["previous"] = archive if archive is not None else fallback
        screen_end = min(world.spent + SCREEN_WINDOW, limit - 4 * cap - 8)
        selected, _ = select(world, choices, screen_end)
        policy = choices[selected]
        proof = normalized_audit(environment, policy, reference, min(limit, world.spent + BUDGET.renew), NEW_ATTEMPT, 0.0)
        if proof["reason"] == "unverified_envelope" and proof["alarm"] is not None:
            raise EnvelopeBreach
        if proof["bound"] > 0:
            result["proof_time"] = world.spent
            deploy(world, policy, proof, save(result, policy), result, limit, None, NEW_ATTEMPT)
    except EnvelopeBreach:
        result["alarms"].append(dict(time=world.spent, reward_only=False, stage="envelope"))
    if environment.blocked or world.spent > limit:
        raise ValueError("reopening search exceeded the protected interaction or action bounds")
    return result


def case(family, mode, draw):
    make = WORLDS[family]
    seed = f"reopen-search:{family}:{draw}"
    change = Random(f"change:{seed}").randint(*CHANGE_WINDOW)
    cutoff = change + RECOVERY
    source = make(family, mode, change, f"source:{seed}")
    try:
        learned = monitored(source, f"learner:{seed}", "identified_decisions")
        if learned["spent"] != TOTAL or learned["blocked"]:
            raise ValueError("the registered source learner violated its limits")
        floor = source.interface.fixed_retreat
        before = ticket_at(learned["tickets"], change - 1)
        previous = ticket_at(learned["tickets"], cutoff)
        restart = abandonment(learned, source.interface)
    finally:
        source.close()
    for arm in ARMS:
        record = learned["records"].get(previous)
        relearned = dict(ran=False, fit_rewards=0, warm_rewards=0, proof_time=None, alarms=[])
        # A future trigger cannot affect the policy at the scoring checkpoint.
        if arm != "registered" and restart is not None and restart[0] < cutoff:
            replay = make(family, mode, change, f"reentry:{seed}")
            try:
                replay.spent = restart[0]
                policy = learned["records"].get(restart[1])
                relearned = search(replay, f"new:{seed}", policy, arm == "incumbent_probes")
                if relearned["ran"]:
                    key = ticket_at(relearned["tickets"], cutoff)
                    record = relearned["records"].get(key)
            finally:
                replay.close()
        yield dict(family=family, regime=mode, arm=arm, draw=draw, initial=learned["initial"] is not None,
                   before_change=before is not None, trigger=restart[0] if restart else None,
                   restart_before_edit=bool(relearned["ran"] and restart[0] < change),
                   has_prior_policy=bool(restart and restart[1]), ran=relearned["ran"], fit_rewards=relearned["fit_rewards"],
                   warm_rewards=relearned["warm_rewards"], proof_time=relearned["proof_time"],
                   certified=bool(relearned["proof_time"] and relearned["proof_time"] <= cutoff),
                   early_proof=bool(relearned["proof_time"] and relearned["proof_time"] <= change), active=record is not None,
                   breach=any(event["stage"] == "envelope" for event in relearned["alarms"]),
                   released=assess(family, mode, seed, record, floor))


def study(family, shard, output):
    lock_live()
    lock_feedback()
    verify_available_feedback()
    rows = [row for draw, mode in product(DRAWS[shard::SHARDS], MODES) for row in case(family, mode, draw)]
    cells = []
    for mode, arm in product(MODES, ARMS):
        group = [row for row in rows if (row["regime"], row["arm"]) == (mode, arm)]
        cells.append(dict(family=family, regime=mode, arm=arm, draws=len(group),
                          **{field: sum(row[field] for row in group) for field in
                             ("initial", "before_change", "has_prior_policy", "ran", "restart_before_edit", "certified",
                              "early_proof", "active", "breach")},
                          **{field: mean(row[field] for row in group) for field in ("fit_rewards", "warm_rewards", "released")}))
    output.mkdir(parents=True, exist_ok=True)
    write_csv(output / "draws.csv", rows)
    write_csv(output / "reopen-search.csv", cells)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--family", choices=WORLDS, required=True)
    parser.add_argument("--shard", choices=range(SHARDS), type=int, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    study(args.family, args.shard, args.output)
