"""Test earlier structural checks along the same protected repair evidence stream."""

import argparse
from itertools import product
from pathlib import Path
from random import Random
from statistics import mean
from unittest.mock import patch

from confirmatory.study import write_csv
from wide_transfer import assignment_repair_development as repair
from wide_transfer.assignment_recertification_development import FAST_AUDIT, RECHECKS
from wide_transfer.assignment_structure_development import read
from wide_transfer.core import episode, select
from wide_transfer.envelope_audit_development import normalized_audit
from wide_transfer.evidence_budget import BUDGET
from wide_transfer.live_response_learner import save
from wide_transfer.replanning_fit import ReplanningFit
from wide_transfer.spatial_fit import ContextPulse
from wide_transfer.structured_decisions import build_bank, learn_trial
from wide_transfer.temporal_transfer_development import probe_digest
from wide_transfer.transport_learner import EnvelopeBreach


ARMS = ("fixed_priority", "early_same_stream")
WORLDS = tuple(repair.WORLDS)
MODES = repair.MODES
DRAWS = range(1058900, 1058908)
SHARDS = 4
SMOKE = 1058960


class EvidenceStream:
    def __init__(self, incumbent, seed):
        self.incumbent = incumbent
        self.actions = incumbent.actions
        self.rng = Random(f"balanced-assignment-probes:{seed}")
        self.writes = [{action: 0 for action in self.actions} for _ in range(3)]
        self.attempts = [{action: 0 for action in self.actions} for _ in range(3)]
        self.probes, self.cost = 0, 0

    def advance(self, world, fit, budget):
        interface = world.interface
        fallback = interface.fallback
        end = world.spent + max(0, budget - self.cost)
        opened = world.spent
        while world.spent + 5 <= end:
            fold = len(fit.trials) % len(self.writes)
            command = min(self.actions, key=lambda action: (self.writes[fold][action], self.attempts[fold][action], action))
            self.attempts[fold][command] += 1
            prefix = self.rng.choices(self.actions, k=self.rng.randrange(min(interface.horizon - 2, 2) + 1))
            path = ContextPulse((*prefix, command), interface.horizon, fallback)
            trial = episode(world, end, path)
            before = read(trial.observation)
            for _, actual, result in trial.trace:
                after = read(result.observation)
                if actual in self.writes[fold] and before is not None and after is not None and (
                        not result.done or result.reward > interface.fixed_retreat):
                    slots = self.incumbent.layout.slots
                    self.writes[fold][actual] += int((before[slots] != after[slots]).sum() == 1)
                before = after
            learn_trial(fit, trial, fallback)
            self.probes += 1
        self.cost += world.spent - opened


def at_alarm(world, reference, learned, seed, deadline, fit_budget, attempt, incumbent, arm, observations,
             make_proposal=repair.proposals):
    interface = world.interface
    start = world.spent
    fit = ReplanningFit(interface, f"fit:{seed}", interface.fixed_retreat, previous={}, archives={})
    stream = EvidenceStream(incumbent, seed)
    protected = 3 * fit_budget // 4
    checkpoints = tuple(count for count in RECHECKS if count < protected) + (protected,)
    snapshot = dict(start=start, evidence=[], audit_started=False, early_cert=False)
    observations.append(snapshot)
    fitted_interactions = 0

    def audit(candidate, limit):
        nonlocal attempt
        attempt += 1
        proof = normalized_audit(world.environment, candidate, reference, limit, attempt, 0.)
        if proof["reason"] == "unverified_envelope" and proof["alarm"] is not None:
            raise EnvelopeBreach
        return proof

    def record(policy, proof, source, choice, ready, scores, offered=None):
        key = save(learned, policy)
        candidates = {choice: key} if offered is None else {name: save(learned, candidate) for name, candidate in offered.items()}
        rewards = sum(t.returned > interface.fixed_retreat for t in fit.trials)
        learned["cycles"].append(dict(start=start, fit_ready=ready, finish=world.spent, policy=key,
                                      selected=choice, proof=proof, screen=scores, initial=False,
                                      assignment=choice == "assignment" and source != "unidentified", source=source,
                                      probes=stream.probes, probe_cost=stream.cost,
                                      bank=candidates, goals=rewards, states=len(fit.state.starts), retained=0, forecast=None,
                                      fit_interactions=fitted_interactions, found=rewards))
        return (policy, proof, key) if proof["bound"] > 0 else None, attempt

    for count in checkpoints:
        if world.spent + max(0, count - stream.cost) + repair.MIN_AUDIT > deadline:
            break
        stream.advance(world, fit, count)
        fitted_interactions = stream.cost
        digest = probe_digest(fit.trials)
        snapshot["evidence"].append((count, world.spent, digest))
        if arm == "fixed_priority" or snapshot["audit_started"]:
            continue
        candidate, source = make_proposal(world, fit.trials, "coverage", incumbent)
        if source in ("revalidated", "rebound"):
            ready = world.spent
            snapshot["audit_started"] = True
            proof = audit(candidate, min(deadline, world.spent + FAST_AUDIT))
            if proof["bound"] > 0:
                snapshot["early_cert"] = True
                return record(candidate, proof, source, "assignment", ready, {})

    spare = min(fit_budget - stream.cost, max(0, deadline - repair.MIN_AUDIT - world.spent))
    before_fit = world.spent
    fit.advance(world, world.spent + spare, spare)
    fitted_interactions += world.spent - before_fit
    ready = world.spent
    candidate, source = make_proposal(world, fit.trials, "coverage", incumbent)
    if source in ("revalidated", "rebound"):
        proof = audit(candidate, min(deadline, world.spent + FAST_AUDIT))
        if proof["bound"] > 0:
            return record(candidate, proof, source, "assignment", ready, {})
    bank = build_bank(fit)
    bank["assignment"] = candidate if candidate is not None else bank["compact"]
    selected, scores = select(world, bank, min(deadline - repair.MIN_AUDIT, world.spent + BUDGET.screen))
    proof = audit(bank[selected], deadline)
    return record(bank[selected], proof, source, selected, ready, scores, offered=bank)


def compare(family, mode, draw):
    original = repair.choose
    reference_trace = None
    for arm in ARMS:
        observations = []

        def choose(world, reference, learned, seed, deadline, fit_budget, attempt, _arm, incumbent=None):
            if incumbent is None:
                return original(world, reference, learned, seed, deadline, fit_budget, attempt, "coverage", incumbent)
            return at_alarm(world, reference, learned, seed, deadline, fit_budget, attempt, incumbent, arm, observations)

        with patch.object(repair, "ARMS", (arm,)), patch.object(repair, "choose", side_effect=choose):
            outcome, = repair.compare(family, mode, draw)
        if arm == "fixed_priority":
            reference_trace = observations[0] if observations else None
        elif observations:
            first = observations[0]
            if (reference_trace is None or first["start"] != reference_trace["start"]
                    or first["evidence"][:1] != reference_trace["evidence"][:1]):
                raise ValueError("the compared repair paths diverged before their first early evidence check")
            if not first["audit_started"] and first["evidence"] != reference_trace["evidence"]:
                raise ValueError("early checks changed the probe stream before an independent audit")
        elif reference_trace is not None:
            raise ValueError("the early arm skipped the first matched repair")
        eligible = [x for x in observations if outcome["edit"] < x["start"] <= outcome["edit"] + repair.RECOVERY]
        yield dict(outcome, early_attempted=sum(x["audit_started"] for x in eligible), early_certificates=sum(x["early_cert"] for x in eligible))


def study(family, shard, output, smoke):
    modes = ("actions", "observation_then_actions") if smoke else MODES
    draws = (SMOKE,) if smoke else DRAWS[shard::SHARDS]
    rows = [row for mode, draw in product(modes, draws) for row in compare(family, mode, draw)]
    summaries = []
    for mode, arm in product(modes, ARMS):
        group = [r for r in rows if (r["regime"], r["arm"]) == (mode, arm)]
        ints = ("early_attempted", "early_certificates", "recertified", "paid_loss")
        values = ("live_fraction", "clock_return", "final_return", "probe_cost")
        summaries.append(dict(family=family, regime=mode, arm=arm, draws=len(group),
                              **{k: sum(r[k] for r in group) for k in ints},
                              **{k: mean(r[k] for r in group) for k in values}))
    output.mkdir(parents=True, exist_ok=True)
    write_csv(output / "draws.csv", rows)
    write_csv(output / "stateful-assignment-evidence.csv", summaries)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--family", choices=WORLDS, required=True)
    parser.add_argument("--shard", type=int, choices=range(SHARDS), default=0)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--smoke", action="store_true")
    study(**vars(parser.parse_args()))
