"""Test if reusing checked response directions restores a live certificate sooner."""

import argparse
from itertools import product
from pathlib import Path
from random import Random

from confirmatory.study import write_csv
from wide_transfer import motion_portfolio_learner as motion
from wide_transfer.core import select
from wide_transfer.decision_switch_audit import compare
from wide_transfer.live_response_learner import save
from wide_transfer.panel import REGIMES
from wide_transfer.protected_monitor_development import actions_to_probe
from wide_transfer.public_response_development import FAMILIES, LAWS, construct, enforced_floor
from wide_transfer.public_response_evaluation import PublicResponseEvaluation
from wide_transfer.public_response_fit import balanced_probes
from wide_transfer.public_response_learner import fit_offer
from wide_transfer.public_response_policy import RecordedResponse
from wide_transfer.response_live_development import SWITCH, fit, run
from wide_transfer.response_transport_development import trajectories, transport
from wide_transfer.stabilizable_feedback_development import WORLDS
from wide_transfer.transport_learner import EnvelopeBreach, empty_proof
from wide_transfer.verify_public_response import verify


DRAWS, SHARDS = range(1072400, 1072408), 4
ARMS = ("fresh_repair", "try_response_transport")
PROBES = 1024


def challenge(world, learned, reference, seed, end, attempt, incumbent):
    start = world.spent
    horizon = world.interface.horizon + 1
    actions = tuple(actions_to_probe(world.interface))
    options = {}
    archive = balanced_probes(world, actions, seed, start + PROBES)
    probe_cost = world.spent - start
    if archive:
        folds = trajectories(archive, incumbent.base)
        for law, dynamics in (("transport_commands", False), ("transport_dynamics", True)):
            policy, _ = transport(incumbent.base, folds, dynamics)
            if policy is not None:
                options[law] = policy
    if not options:
        key = save(learned, incumbent)
        learned["cycles"].append(dict(start=start, finish=world.spent, bank={"incumbent": key}, selected="unchecked_transport",
                                      policy=key, proof=empty_proof("no_checked_transport"), screen={}, goals=None, states=None,
                                      fit_interactions=probe_cost, response_transport=True))
        return None, attempt
    options["checked_incumbent"] = incumbent
    focus = min(4 * horizon, (end - world.spent) // 4)
    choice, scores = select(world, options, world.spent + focus)
    picked = options[choice]
    attempt += 1
    original = motion.certify(world, incumbent, reference, world.spent + (end - world.spent) // 3, attempt)
    chosen, proof, checked = incumbent, original, "checked_incumbent"
    relative = None
    if choice != "checked_incumbent":
        attempt += 1
        cutoff = world.spent + (end - world.spent) // 2 if original["bound"] > 0 else end
        updated = motion.certify(world, picked, reference, cutoff, attempt)
        if updated["bound"] > 0:
            if original["bound"] > 0:
                attempt += 1
                relative = compare(world, incumbent, picked, end, f"live-response-switch:{seed}", attempt=attempt,
                                   stop_on_disagreement=True)
                if relative.paid_losses:
                    raise EnvelopeBreach
            if relative is None or relative.disagreement_time is not None:
                chosen, proof, checked = picked, updated, choice
    key = save(learned, chosen)
    learned["cycles"].append(dict(start=start, finish=world.spent, bank={k: save(learned, p) for k, p in options.items()},
                                  selected=checked, policy=key, proof=proof, screen=scores, goals=None, states=None,
                                  fit_interactions=probe_cost, response_transport=True))
    return ((chosen, proof, key) if proof["bound"] > 0 else None), attempt


def repair(world, learned, reference, seed, end, effort, attempt, incumbent):
    cap = world.interface.horizon + 1
    remaining = end - world.spent
    allowance = min(4096, remaining // 2)
    if isinstance(incumbent.base, RecordedResponse) and allowance >= PROBES + max(768, 9 * cap):
        result, attempt = challenge(world, learned, reference, seed, world.spent + allowance, attempt, incumbent)
        if result is not None:
            return result, attempt
    if end - world.spent >= effort + max(768, 8 * cap):
        return fit_offer(world, learned, reference, seed, end, effort, attempt, incumbent)
    return None, attempt


def study(family, shard, output):
    verify()
    if not 0 <= shard < SHARDS:
        raise ValueError("out-of-range live response transport shard")
    panel = PublicResponseEvaluation("live-response-transport", FAMILIES, construct, LAWS.__getitem__, lambda *_: (.25, 1.),
                                     enforced_floor)
    rows = []
    for draw in DRAWS[shard::SHARDS]:
        seed = f"live-response-transport:{family}:{draw}"
        policy = fit(family, seed)
        switch = Random(f"change:{seed}").randint(*SWITCH)
        for regime, arm in product(REGIMES, ARMS):
            repairs = []

            def measured(world, learned, reference, repair_seed, end, effort, attempt, incumbent):
                process = repair if arm == "try_response_transport" else fit_offer
                before = len(learned["cycles"])
                result, count = process(world, learned, reference, repair_seed, end, effort, attempt, incumbent)
                repairs.extend(learned["cycles"][before:])
                return result, count

            values = run(panel, family, regime, seed, switch, "payout_and_response", policy, repair=measured)
            recertified = [r for r in repairs if r.get("response_transport") and r["proof"]["bound"] > 0]
            rows.append(dict(family=family, regime=regime, draw=draw, arm=arm, **values,
                             transport_checks=sum(bool(row.get("response_transport")) for row in repairs),
                             transport_certificates=len(recertified),
                             restored_by_transport=sum(r["selected"] != "checked_incumbent" for r in recertified)))
    output.mkdir(parents=True, exist_ok=True)
    write_csv(output / "draws.csv", rows)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--family", required=True, choices=WORLDS)
    parser.add_argument("--shard", required=True, type=int)
    parser.add_argument("--output", required=True, type=Path)
    study(**vars(parser.parse_args()))
