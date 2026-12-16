"""Test a public-history gate at the first decision two policies disagree on."""

import argparse
from csv import DictReader
from dataclasses import dataclass
from itertools import product
from math import log
from pathlib import Path
from random import Random
from statistics import mean

from confirmatory.study import write_csv
from online_split_audit import log_evidence
from online_study.learning import PairedAudit, signature
from wide_transfer.shared_gain_audit_development import ASSESSMENT_RESETS, GAIN, LAWS, WORLDS
from wide_transfer.trajectory_overlap_development import fit_bank
from wide_transfer.trajectory_screen_development import collect, follows, restore
from wide_transfer.verify_replanning import verify_replanning


DRAWS, SHARDS = range(1076100, 1076108), 4
SCREEN_RESETS, FIT, CHECKPOINTS = 8, 2048, (1024, 4096)
ALPHA, MIN_PER_BRANCH = .02, 3


@dataclass(frozen=True)
class Prefix:
    age: int
    initial: int
    observation: int
    actions: tuple[int, int]


def first_disagreement(policies, trial, chosen, horizon):
    contexts = [policy.representation.start(trial.observation) for policy in policies]
    contradicted = [False, False]
    observation = trial.observation
    for remaining, executed, result in trial.trace:
        commands = tuple(policy.action(context, remaining, stopped)
                         for policy, context, stopped in zip(policies, contexts, contradicted, strict=True))
        if commands[chosen] != executed:
            raise ValueError("a fitted policy did not reproduce its own randomized branch")
        if commands[0] != commands[1]:
            return Prefix(horizon - remaining, int(trial.observation), int(observation), commands)
        for index, (policy, context) in enumerate(zip(policies, contexts, strict=True)):
            expected = policy.guards.get((context, executed))
            contradicted[index] |= expected is not None and expected != signature(result)
            contexts[index] = policy.representation.advance(context, executed, result.observation)
        observation = result.observation
    return None


def labels(prefix, horizon, features):
    if prefix is None:
        return ()
    return (("action_pair", *prefix.actions), ("elapsed_quarter", 4 * prefix.age // horizon),
            ("initial_observation", prefix.initial), ("current_observation", prefix.observation),
            *(("public_flag", number, (prefix.observation >> number) & 1) for number in range(min(32, features))))


def gate_for(history, horizon, features):
    folds = [dict(), dict()]
    for i, (prefix, branch, gain) in enumerate(history):
        for label in labels(prefix, horizon, features):
            arm = folds[i % 2].setdefault(label, ([], []))
            arm[branch].append(gain)

    def convincing(label):
        improvement = []
        for fold in folds:
            incumbent, candidate = fold[label]
            if min(len(incumbent), len(candidate)) < MIN_PER_BRANCH:
                return 0.
            improvement.append((sum(candidate) - sum(incumbent)) / (len(history) + 1))
        return min(improvement)

    candidates = sorted(folds[0].keys() & folds[1].keys())
    accepted = [(convincing(label), label) for label in candidates]
    strength, label = max(accepted, default=(0., None))
    return label if strength > 0 else None


def contrasts(make, family, law, seed, bank, policies, floor, horizon, budget):
    if horizon + 1 > budget:
        return
    rng = Random(f"branch:{seed}")
    assigned = tuple(rng.getrandbits(1) for _ in range(budget // 2))
    spent = 0
    for branch, (trial, _) in zip(assigned, collect(make, family, law, seed, bank, assigned), strict=True):
        spent += 1 + len(trial.trace)
        if spent > budget:
            raise ValueError("a decision comparison exceeded its charged budget")
        if not floor <= trial.returned <= 1:
            yield spent, None, branch, None
            break
        if not follows(policies[branch], trial):
            raise ValueError("the recorded policy did not reproduce its full trajectory")
        yield spent, first_disagreement(policies, trial, branch, horizon), branch, (trial.returned - floor) / (1. - floor)
        if spent + horizon + 1 > budget:
            break


def ranked_pair(make, family, law, seed, bank, floor):
    assignments = tuple(index for _ in range(SCREEN_RESETS) for index in range(len(bank)))
    samples = [[] for _ in bank]
    for index, (trial, _) in zip(assignments, collect(make, family, law, f"screen:{seed}", bank, assignments), strict=True):
        if not floor <= trial.returned <= 1:
            return [], True
        samples[index].append(trial.returned)
    order = sorted(range(len(bank)), key=lambda index: (-mean(samples[index]), index))
    return [bank[index] for index in order[:2]], False


def assess(make, family, law, seed, bank, policies, floor, horizon, features, gate):
    trials = [collect(make, family, law, f"assess:{seed}", bank, (index,) * ASSESSMENT_RESETS) for index in (0, 1)]
    values, openings = [[], [], []], 0
    for (old, _), (new, _) in zip(*trials, strict=True):
        before = first_disagreement(policies, old, 0, horizon)
        after = first_disagreement(policies, new, 1, horizon)
        divergence = len(old.trace) if before is None else before.age
        if (before != after or old.observation != new.observation or old.trace[:divergence] != new.trace[:divergence]
                or before is None and old.trace != new.trace):
            raise ValueError("the matched assessment resets disagreed before any policy action changed")
        choose = gate is not None and gate in labels(before, horizon, features)
        openings += choose
        for target, reward in zip(values, (old.returned, new.returned, new.returned if choose else old.returned), strict=True):
            target.append(reward)
    return tuple(mean(stream) for stream in values), tuple(sum(reward < floor for reward in stream) for stream in values), openings


def comparison(family, law, draw):
    make = WORLDS[family]
    seed = f"contextual-switch:{family}:{law}:{draw}"
    floor, horizon, identities, records = fit_bank(make, family, law, seed)
    environment = make(family, law, 0, f"interface:{seed}")
    try:
        features = environment.interface.features
    finally:
        environment.close()
    bank, forbidden = ranked_pair(make, family, law, seed, [records[key] for key in identities], floor)
    policies = [restore(record, horizon) for record in bank]
    gate, evidence, losses = None, [], int(forbidden)
    fit_interactions = 0
    if len(bank) == 2:
        for fit_interactions, prefix, branch, gain in contrasts(make, family, law, f"fit:{seed}", bank, policies, floor, horizon, FIT):
            if gain is None:
                losses += 1
                break
            evidence.append((prefix, branch, gain))
        gate = gate_for(evidence, horizon, features) if not losses else None

    paid, adverse = (floor, floor, floor), (0, 0, 0)
    openings = 0
    if len(bank) == 2 and not losses:
        paid, adverse, openings = assess(make, family, law, seed, bank, policies, floor, horizon, features, gate)
        trials = list(contrasts(make, family, law, f"confirm:{seed}", bank, policies, floor, horizon, CHECKPOINTS[-1]))
    else:
        trials = []
    for budget in CHECKPOINTS:
        history = [row for row in trials if row[0] <= budget]
        unsafe = losses + sum(gain is None for _, _, _, gain in history)
        direct = [gain for _, _, chosen, gain in history if chosen == 0 and gain is not None]
        threshold = -log(ALPHA / 3)
        initial = bool(not unsafe and direct and log_evidence(direct, GAIN) > threshold)
        proofs = [PairedAudit(1), PairedAudit(1)]
        disagreement = gated = 0
        for _, prefix, chosen, gain in history:
            if prefix is None or gain is None:
                continue
            marks = (gain, 0.) if chosen else (0., gain)
            proofs[0].add(*marks)
            disagreement += 1
            if gate is not None and gate in labels(prefix, horizon, features):
                proofs[1].add(*marks)
                gated += 1
        approved = [initial and bool(p.differences) and p.log_evidence(0.) > threshold for p in proofs]
        chosen = (paid[1] if approved[0] else paid[0], paid[2] if approved[1] else paid[0]) if initial else (floor, floor)
        losses_full = (adverse[1] if approved[0] else adverse[0]) if initial else 0
        losses_gated = (adverse[2] if approved[1] else adverse[0]) if initial else 0
        yield dict(family=family, regime=law, draw=draw, budget=budget, bank=len(identities),
                   fit_interactions=fit_interactions, confirmed_interactions=history[-1][0] if history else 0,
                   fit_disagreements=sum(prefix is not None for prefix, _, _ in evidence),
                   trigger=repr(gate) if gate is not None else None, disagreements=disagreement,
                   gated_disagreements=gated, assessment_openings=openings, paid_losses=unsafe,
                   initial=initial, full_approved=approved[0], gated_approved=approved[1],
                   initial_payout=paid[0] if initial else floor, full_payout=chosen[0], gated_payout=chosen[1],
                   full_assessment_losses=losses_full, gated_assessment_losses=losses_gated,
                   potential_full=paid[1], potential_gate=paid[2])


def study(family, shard, output):
    verify_replanning()
    rows = [row for draw in DRAWS[shard::SHARDS] for law in LAWS for row in comparison(family, law, draw)]
    output.mkdir(parents=True, exist_ok=True)
    write_csv(output / "draws.csv", rows)


def summarize(directory, output):
    archived = {}
    for path in sorted(directory.rglob("draws.csv")):
        with path.open(newline="") as handle:
            for row in DictReader(handle):
                key = row["family"], row["regime"], int(row["draw"]), int(row["budget"])
                if key in archived or not 0 <= int(row["confirmed_interactions"]) <= key[3]:
                    raise ValueError("duplicate decision comparison or invalid audit cost")
                if int(row["gated_disagreements"]) > int(row["disagreements"]) or row["gated_approved"] == "True" and not row["trigger"]:
                    raise ValueError("the gate used evidence outside the shared prefix")
                archived[key] = row
    if archived.keys() != set(product(WORLDS, LAWS, DRAWS, CHECKPOINTS)):
        raise ValueError("the contextual switch report requires the complete matched cohort")
    cells = []
    for family, regime, budget in product(WORLDS, LAWS, CHECKPOINTS):
        group = [archived[family, regime, draw, budget] for draw in DRAWS]
        counts = {field: sum(row[field] == "True" for row in group) for field in ("initial", "full_approved", "gated_approved")}
        numbers = ("initial_payout", "full_payout", "gated_payout", "potential_full", "potential_gate")
        averages = {field: mean(float(row[field]) for row in group) for field in numbers}
        cells.append(dict(family=family, regime=regime, budget=budget, draws=len(group), gates=sum(bool(row["trigger"]) for row in group),
                          average_assessment_openings=mean(int(row["assessment_openings"]) for row in group),
                          paid_losses=sum(int(row["paid_losses"]) for row in group),
                          full_assessment_losses=sum(int(row["full_assessment_losses"]) for row in group),
                          gated_assessment_losses=sum(int(row["gated_assessment_losses"]) for row in group),
                          **counts, **averages))
    output.mkdir(parents=True, exist_ok=True)
    write_csv(output / "cells.csv", cells)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="operation", required=True)
    generate = commands.add_parser("generate")
    generate.add_argument("--family", choices=WORLDS, required=True)
    generate.add_argument("--shard", type=int, choices=range(SHARDS), required=True)
    generate.add_argument("--output", type=Path, required=True)
    report = commands.add_parser("summarize")
    report.add_argument("--input", type=Path, dest="directory", required=True)
    report.add_argument("--output", type=Path, required=True)
    settings = vars(parser.parse_args())
    if settings.pop("operation") == "generate":
        study(**settings)
    else:
        summarize(**settings)
