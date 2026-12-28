"""Separate the time needed to identify a repair, screen it, and earn a fresh certificate."""

import argparse
from itertools import product
from pathlib import Path
from statistics import mean
from unittest.mock import patch

from confirmatory.study import write_csv
from wide_transfer import assignment_repair_development as repair
from wide_transfer.core import select
from wide_transfer.envelope_audit_development import normalized_audit
from wide_transfer.evidence_budget import BUDGET
from wide_transfer.live_response_learner import save
from wide_transfer.replanning_fit import ReplanningFit
from wide_transfer.structured_decisions import build_bank
from wide_transfer.temporal_transfer_development import probe_digest
from wide_transfer.transport_learner import EnvelopeBreach


ARMS = ("screen", "priority_audit", "staged_audit")
WORLDS = tuple(repair.WORLDS)
MODES = repair.MODES
DRAWS = range(1058000, 1058008)
SHARDS = 4
SMOKE = 1058060
RECHECKS = (768, 1536)
FAST_AUDIT = 512


def select_repair(world, reference, learned, seed, deadline, fit_budget, attempt, incumbent, arm, trace):
    start = world.spent
    interface = world.interface
    fit = ReplanningFit(interface, f"fit:{seed}", interface.fixed_retreat, previous={}, archives={})
    doses = (*RECHECKS, fit_budget) if arm == "staged_audit" else (fit_budget,)
    probes, cost = 0, 0

    def certify(candidate, until):
        nonlocal attempt
        attempt += 1
        proof = normalized_audit(world.environment, candidate, reference, until, attempt, 0.0)
        if proof["reason"] == "unverified_envelope" and proof["alarm"] is not None:
            raise EnvelopeBreach
        return proof

    def close(candidate, choice, proof, score, source, fit_ready):
        key = save(learned, candidate)
        assigned = choice == "assignment" and source != "unidentified"
        learned["cycles"].append(dict(start=start, fit_ready=fit_ready, finish=world.spent, policy=key, selected=choice,
                                      proof=proof, screen=score, initial=False, assignment=assigned, source=source,
                                      probes=probes, probe_cost=cost,
                                      found=sum(trial.returned > interface.fixed_retreat for trial in fit.trials)))
        return (candidate, proof, key) if proof["bound"] > 0 else None, attempt

    checked, tried = [], False
    for dose in doses:
        remaining = start + dose - world.spent
        if remaining <= 0:
            continue
        last = dose == fit_budget
        probe_seed = seed if arm != "staged_audit" else f"{seed}:{dose}"
        measured, spent = repair.action_probes(world, fit, incumbent, remaining, probe_seed, target_coverage=True)
        probes += measured
        cost += spent
        fit.advance(world, start + dose, remaining - spent)
        candidate, source = repair.proposals(world, fit.trials, "coverage", incumbent)
        ready = world.spent
        checked.append(dict(time=ready, dose=dose, evidence=probe_digest(fit.trials), source=source))
        evidence = source in ("rebound", "revalidated")
        if arm != "screen" and evidence and not tried:
            tried = True
            proof = certify(candidate, min(deadline, world.spent + FAST_AUDIT))
            trace.append(dict(start=start, ready=ready, proof=world.spent, accepted=proof["bound"] > 0, checks=checked))
            if proof["bound"] > 0:
                return close(candidate, "assignment", proof, {}, source, ready)
        if last:
            break

    ready = world.spent
    bank = build_bank(fit)
    bank["assignment"] = candidate if candidate is not None else bank["compact"]
    choice, score = select(world, bank, min(deadline - repair.MIN_AUDIT, world.spent + BUDGET.screen))
    proof = certify(bank[choice], deadline)
    if not tried:
        trace.append(dict(start=start, ready=ready, proof=None, accepted=False, checks=checked))
    return close(bank[choice], choice, proof, score, source, ready)


def compare(family, mode, draw):
    original = repair.choose
    shared = None
    for arm in ARMS:
        trace = []

        def choose(world, reference, learned, seed, deadline, fit_budget, attempt, _arm, incumbent=None):
            if incumbent is None:
                return original(world, reference, learned, seed, deadline, fit_budget, attempt, "coverage", incumbent)
            return select_repair(world, reference, learned, seed, deadline, fit_budget, attempt, incumbent, arm, trace)

        with patch.object(repair, "ARMS", (arm,)), patch.object(repair, "choose", side_effect=choose):
            row, = repair.compare(family, mode, draw)
        eligible = [item for item in trace if row["edit"] < item["start"] <= row["edit"] + repair.RECOVERY]
        first = trace[0] if trace else None
        if arm == "screen":
            shared = first
        if arm == "priority_audit":
            if (first is None) != (shared is None) or (first is not None and
                    (first["start"], first["checks"][0]) != (shared["start"], shared["checks"][0])):
                raise ValueError("the priority and screened repair paths diverged before selecting a policy")
        revalidated = [record["time"] for item in eligible for record in item["checks"]
                       if record["source"] in ("rebound", "revalidated") and record["time"] <= row["edit"] + repair.RECOVERY]
        yield dict(row, priority_attempts=sum(item["proof"] is not None for item in eligible),
                   priority_passes=sum(item["accepted"] for item in eligible),
                   passes_before_cutoff=sum(item["accepted"] and item["proof"] <= row["edit"] + repair.RECOVERY for item in eligible),
                   first_revalidated=min(revalidated, default=None),
                   revalidation_to_certificate=(row["fresh_cert"] - min(revalidated)
                                                if revalidated and row["fresh_cert"] is not None and row["fresh_cert"] >= min(revalidated) else None))


def study(family, shard, output, smoke):
    modes = ("actions", "observation_then_actions") if smoke else MODES
    draws = (SMOKE,) if smoke else DRAWS[shard::SHARDS]
    rows = [record for draw, mode in product(draws, modes) for record in compare(family, mode, draw)]
    cells = []
    for mode, arm in product(modes, ARMS):
        group = [r for r in rows if (r["regime"], r["arm"]) == (mode, arm)]
        lag = [r["revalidation_to_certificate"] for r in group if r["revalidation_to_certificate"] is not None]
        fields = ("priority_attempts", "priority_passes", "passes_before_cutoff", "recertified", "clock_live", "final_live", "paid_loss")
        cells.append(dict(family=family, regime=mode, arm=arm, draws=len(group), lag=mean(lag) if lag else None,
                          **{key: sum(r[key] for r in group) for key in fields},
                          **{key: mean(r[key] for r in group) for key in ("live_fraction", "clock_return", "final_return")}))
    output.mkdir(parents=True, exist_ok=True)
    write_csv(output / "draws.csv", rows)
    write_csv(output / "assignment-recertification.csv", cells)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--family", choices=WORLDS, required=True)
    parser.add_argument("--shard", type=int, choices=range(SHARDS), default=0)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--smoke", action="store_true")
    study(**vars(parser.parse_args()))
