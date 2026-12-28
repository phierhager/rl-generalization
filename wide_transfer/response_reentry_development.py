"""Replay protected re-entry after the complete learner reaches a lasting retreat."""

import argparse
from pathlib import Path
from random import Random

from confirmatory.study import write_csv
from online_study.learning import Controller, Representation
from wide_transfer import adaptive_structure_learner as structure
from wide_transfer.continual_evaluation import CHANGE_WINDOW, EARLY, RECOVERY, TOTAL
from wide_transfer.core import episode
from wide_transfer.evidence_budget import BUDGET
from wide_transfer.exploration_gate_development import permits_exploration
from wide_transfer.live_response_learner import ARMS as MONITOR_ARMS, ATTEMPT_OFFSET, deploy
from wide_transfer.paid_outcome_review import PayoffObserver
from wide_transfer.panel import REGIMES
from wide_transfer.public_readout_development import expose_public
from wide_transfer.public_response_development import FAMILIES, LAWS, construct, enforced_floor
from wide_transfer.public_response_learner import fit_offer, kind, restore
from wide_transfer.public_response_policy import RecordedResponse
from wide_transfer.response_live_development import ObservedTrials
from wide_transfer.response_transport_live_development import repair
from wide_transfer.stabilizable_feedback_development import WORLDS
from wide_transfer.study import ticket_at
from wide_transfer.transport_learner import EnvelopeBreach
from wide_transfer.transport_response_evaluation import TransportResponseEvaluation
from wide_transfer.transport_response_learner import Monitors, ResponseWatch
from wide_transfer.verify_public_response import verify


DRAWS, SHARDS = range(1072900, 1072908), 4
ARMS = ("registered", "fresh_reentry", "retained_reentry")
WAIT, ATTEMPTS = 1024, 2


def replay(panel, family, regime, seed, switch, idle, archive, use_previous):
    source = expose_public(panel.construct(family, regime, switch, f"reentry:{seed}"))
    try:
        source.spent = idle
        ledger = PayoffObserver(source)
        world = ObservedTrials(source)
        interface = world.interface
        reference = Controller(Representation(), interface.fallback)
        incumbent = restore(archive, interface) if use_previous and archive is not None else None
        learned = dict(records={}, cycles=[], alarms=[], tickets=[], layout_repair=[], completion_repair=[])
        attempt, reopens = 2 * ATTEMPT_OFFSET, 0
        minimum = BUDGET.repair_fit + max(768, 8 * (interface.horizon + 1))
        try:
            while reopens < ATTEMPTS and TOTAL - world.spent >= WAIT + minimum:
                earliest = world.spent + WAIT
                while world.spent < earliest:
                    episode(world, earliest, reference)
                limit = min(TOTAL, world.spent + BUDGET.repair_total)
                repair_seed = f"reentry-fit:{seed}:{reopens}"
                if incumbent is not None and use_previous:
                    result, attempt = repair(world, learned, reference, repair_seed, limit, BUDGET.repair_fit, attempt, incumbent)
                else:
                    result, attempt = fit_offer(world, learned, reference, repair_seed, limit, BUDGET.repair_fit, attempt)
                reopens += 1
                if result is None:
                    continue
                incumbent = result[0]
                pulses = structure.monitor_for(world, incumbent, repair_seed, MONITOR_ARMS[1], None)
                watch = ResponseWatch(incumbent.base, repair_seed) if isinstance(incumbent.base, RecordedResponse) else None
                world.watch = watch
                try:
                    monitor = Monitors(pulses, watch) if watch is not None else pulses
                    attempt, _ = deploy(world, *result, learned, TOTAL, monitor, attempt)
                finally:
                    world.watch = None
        except EnvelopeBreach:
            learned["alarms"].append(dict(time=world.spent, reward_only=False, stage="envelope"))
        if source.blocked or world.spent > TOTAL:
            raise ValueError("the protected re-entry violated a registered interface or budget")
        return dict(learned, reopens=reopens, loss=any(row.reward < ledger.floor for row in ledger.paid))
    finally:
        source.close()


def case(panel, family, law, draw):
    seed = f"response-reentry:{family}:{draw}"
    switch = Random(f"change:{seed}").randint(*CHANGE_WINDOW)
    clock = switch + Random(f"recovery-clock:{seed}").randint(EARLY, RECOVERY)
    cutoff = switch + RECOVERY
    learned, _ = panel.learn(family, law, seed, switch, True)
    idle = learned.get("retreat_start", TOTAL)
    saved = learned["records"]
    last = max(learned["tickets"], key=lambda row: row["end"], default=None)
    incumbent = saved.get(last["policy"]) if last else None
    policy = incumbent if kind(incumbent) else None
    held = not any(event["stage"] == "envelope" for event in learned["alarms"])
    summary = construct(family, law, 0, "response-reentry-interface")
    try:
        safe = permits_exploration(summary.interface, enforced_floor(family, law))
    finally:
        summary.close()
    for arm in ARMS:
        optional = dict(records={}, tickets=[], cycles=[], reopens=0, loss=False)
        if arm != "registered" and idle + WAIT < cutoff and held and safe:
            optional = replay(panel, family, law, seed, switch, idle, policy, arm == "retained_reentry")

        def release(at):
            if optional["reopens"] and at >= idle:
                return optional["records"].get(ticket_at(optional["tickets"], at))
            return saved.get(ticket_at(learned["tickets"], at))

        timings = [cycle["finish"] for cycle in optional["cycles"] if cycle["proof"]["bound"] > 0 and cycle["finish"] <= cutoff]
        yield dict(family=family, regime=law, draw=draw, arm=arm, initial=learned["initial"] is not None, idle=idle,
                   edit=switch, clock=clock, cutoff=cutoff, archived_response=policy is not None, reopens=optional["reopens"],
                   certificate=min(timings, default=None), paid_loss=learned["paid"]["loss"] or optional["loss"],
                   sampled=panel.score(family, law, seed, release(clock))["value"],
                   final=panel.score(family, law, seed, release(cutoff))["value"])


def study(family, shard, output):
    verify()
    if not 0 <= shard < SHARDS:
        raise ValueError("out-of-range response re-entry shard")
    panel = TransportResponseEvaluation("response-reentry", FAMILIES, construct, LAWS.__getitem__, lambda *_: (.25, 1.),
                                        enforced_floor)
    rows = [row for draw in DRAWS[shard::SHARDS] for law in REGIMES for row in case(panel, family, law, draw)]
    output.mkdir(parents=True, exist_ok=True)
    write_csv(output / "draws.csv", rows)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--family", required=True, choices=WORLDS)
    parser.add_argument("--shard", required=True, type=int)
    parser.add_argument("--output", type=Path, required=True)
    study(**vars(parser.parse_args()))
