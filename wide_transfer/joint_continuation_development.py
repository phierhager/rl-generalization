"""Measure whether protected local policy improvements compose over time."""

import argparse
from dataclasses import dataclass
from math import comb
from pathlib import Path
from random import Random
from statistics import mean, median_low

import numpy as np

from confirmatory.study import write_csv
from online_split_audit import lower_mean
from wide_transfer import response_generalization_panel as design
from wide_transfer.adaptive_bank_headroom import bank_keys
from wide_transfer.certified_feedback_switch_study import DRAWS
from wide_transfer.continual_evaluation import TOTAL
from wide_transfer.core import episode
from wide_transfer.evidence_budget import BUDGET
from wide_transfer.monitored_stage_counts import verified_shard
from wide_transfer.prefix_shadow_development import collect
from wide_transfer.protected_monitor_development import actions_to_probe
from wide_transfer.public_readout_development import expose_public
from wide_transfer.public_response_learner import restore
from wide_transfer.transport_learner import CheckedTrials


ARMS = ("archived", "additive", "joint")
OFFSETS = (1, 4, 12)
STRIDE, OFFSET = 16, 2
RANK, CONFIRM, ASSESS = 16, 64, 32
MIN_PER_FOLD, ALPHA = 4, .01
LIFT, LIFT_ERROR = .025, .05


@dataclass(frozen=True)
class Change:
    first: int
    second: int
    commands: tuple


class Intervention:
    def __init__(self, base, horizon, change, combination):
        self.base, self.horizon = base, horizon
        self.representation, self.fallback = base.representation, base.fallback
        self.guards, self.table = self, base.table
        self.rules = {age: command for slot, (age, command) in
                      enumerate(zip((change.first, change.second), change.commands, strict=True)) if combination & (1 << slot)}
        self.replaced, self.count = False, 0

    def action(self, context, remaining, abort=False):
        command = self.base.action(context, remaining, abort)
        substitute = self.rules.get(self.horizon - remaining, command) if not abort and command != self.fallback else command
        self.replaced = substitute != command
        self.count += self.replaced
        return substitute

    def get(self, key):
        return None if self.replaced else self.base.guards.get(key)


def choose_change(replay, actions, draw, seed):
    length = median_low([t.commands for t in replay.outcomes])
    if length < 2 or len(actions) < 2:
        return None
    gap = min(OFFSETS[(draw // STRIDE) % len(OFFSETS)], length - 1)
    first = (length - gap - 1) // 2
    ages = first, first + gap
    rng = Random(f"joint-commands:{seed}")
    commands = []
    for age in ages:
        issued = [trial.trace[age][1] for trial in replay.traces if len(trial.trace) > age]
        common = max(actions, key=issued.count)
        commands.append(rng.choice([command for command in actions if command != common]))
    return Change(*ages, tuple(commands))


def execute(family, law, source, record, change, mask):
    native = expose_public(design.NativeEpisodes(family, law, 0, source))
    try:
        world = CheckedTrials(native)
        horizon = native.interface.horizon
        policy = Intervention(restore(record, native.interface), horizon, change, mask)
        trace = episode(world, horizon + 1, policy)
        if native.blocked or native.spent != 1 + len(trace.trace) or trace.returned < native.interface.fixed_retreat:
            raise ValueError("the paired action experiment exceeded its protected limits")
        return trace, policy.count, native.spent
    finally:
        native.close()


def block(family, law, source, record, change):
    executions = [execute(family, law, source, record, change, mask) for mask in range(4)]
    for left, right, age in ((0, 1, change.first), (2, 3, change.first), (0, 2, change.second), (1, 3, change.second)):
        a, b = executions[left][0], executions[right][0]
        if a.observation != b.observation or a.trace[:age] != b.trace[:age]:
            raise ValueError("paired continuations diverged before their common intervention")
    return tuple(trace.returned for trace, _, _ in executions), tuple(count for _, count, _ in executions), sum(
        spent for _, _, spent in executions)


def nominations(data):
    if len(data) < 2 * MIN_PER_FOLD:
        return (0, 0, 0)
    returns = np.asarray(data)
    differences = returns - returns[:, :1]
    folds = np.asarray([differences[fold::2].mean(axis=0) for fold in range(2)])
    additive = folds.copy()
    additive[:, 3] = additive[:, 1] + additive[:, 2]
    return 0, int(additive.min(axis=0).argmax()), int(folds.min(axis=0).argmax())


def interaction(rows):
    return float(np.mean(rows[:, 3] - rows[:, 1] - rows[:, 2] + rows[:, 0]))


def paid_bound(returns, floor, tail):
    return (1. - floor) * lower_mean((returns - floor) / (1. - floor), tail)


def relative_bound(returns, original, floor, tail):
    width = 1. - floor
    difference = (returns - original) / width
    return width * (2 * lower_mean((difference + 1.) / 2., tail) - 1.)


def released_lift(family, rows):
    by_identity = {(r["regime"], r["draw"], r["arm"]): r["released"] for r in rows}
    draws = sorted({r["draw"] for r in rows})
    for control in ARMS[:2]:
        deltas = [mean(by_identity[regime, draw, "joint"] - by_identity[regime, draw, control]
                       for regime in design.regimes(family)) for draw in draws]
        wins = sum(delta > 1e-12 for delta in deltas)
        losses = sum(delta < -1e-12 for delta in deltas)
        n = wins + losses
        probability = sum(comb(n, k) for k in range(wins, n + 1)) / 2 ** n
        lift = mean(deltas)
        yield dict(family=family, control=control, draws=len(draws), mean_lift=lift, wins=wins, losses=losses, p=probability,
                   passed=lift >= LIFT and probability <= LIFT_ERROR / (2 * len(design.WITNESSES)))


def compare(row):
    family, law, draw = (row[name] for name in ("family", "regime", "draw"))
    spec = design.FAMILIES[family]
    floor = spec.baseline
    seed = f"joint-continuation:{family}:{law}:{draw}"
    native = design.NativeEpisodes(family, law, 0, f"catalogue:{seed}")
    try:
        actions = actions_to_probe(native.interface)
    finally:
        native.close()
    learner = row["learner"]
    keys = bank_keys(learner["cycles"][:1])
    records = learner["records"]
    ranked = {key: collect(family, law, f"ranking:{seed}", records[key], RANK) for key in keys}

    def priority(key):
        source = ranked[key].outcomes
        return mean(item.protected for item in source), sum(item.exposure for item in source)

    best = max(ranked, key=priority) if ranked else None
    record = records[best] if best is not None else None
    change = choose_change(ranked[best], actions, draw, seed) if best is not None else None
    screening, fit_cost, confirmation_cost, assessment_cost = [], 0, 0, 0
    changed = [0] * 4
    if change is not None:
        cap = 4 * (spec.horizon + 1)
        while fit_cost + cap <= BUDGET.fit:
            returns, counts, spent = block(family, law, f"fit:{seed}:{len(screening)}", record, change)
            screening.append(returns)
            changed = [total + count for total, count in zip(changed, counts, strict=True)]
            fit_cost += spent
        confirmation = [block(family, law, f"audit:{seed}:{index}", record, change) for index in range(CONFIRM)]
        assessments = [block(family, law, f"score:{seed}:{index}", record, change) for index in range(ASSESS)]
        confirmation_cost = sum(item[2] for item in confirmation)
        assessment_cost = sum(item[2] for item in assessments)
        confirmed = np.asarray([item[0] for item in confirmation])
        measured = np.asarray([item[0] for item in assessments])
    elif record is not None:
        confirmation = collect(family, law, f"audit:{seed}", record, CONFIRM)
        assessments = collect(family, law, f"score:{seed}", record, ASSESS)
        confirmation_cost, assessment_cost = confirmation.charged, assessments.charged
        confirmed = np.tile([item.protected for item in confirmation.outcomes], (4, 1)).T
        measured = np.tile([item.protected for item in assessments.outcomes], (4, 1)).T
    else:
        confirmed, measured = np.full((CONFIRM, 4), floor), np.full((ASSESS, 4), floor)

    tail = ALPHA / 5
    incumbent = paid_bound(confirmed[:, 0], floor, tail) > 0
    for arm, selected in zip(ARMS, nominations(screening), strict=True):
        advantage = relative_bound(confirmed[:, selected], confirmed[:, 0], floor, tail) if selected else None
        upgrade = selected != 0 and advantage > 0 and paid_bound(confirmed[:, selected], floor, tail) > 0
        paid = float(measured[:, selected].mean())
        yield dict(family=family, regime=law, draw=draw, arm=arm, nominated=selected, upgrade=upgrade,
                   first=change.first if change else None, spacing=change.second - change.first if change else None,
                   fit_pairs=len(screening), replacements=changed[selected], incumbent_approved=incumbent,
                   ranking_cost=sum(item.charged for item in ranked.values()), fit_cost=fit_cost,
                   confirmation_cost=confirmation_cost, assessment_cost=assessment_cost, relative_lower=advantage,
                   candidate=paid, released=paid if upgrade else float(measured[:, 0].mean()) if incumbent else floor,
                   interaction=interaction(measured) if change else None,
                   first_effect=float((measured[:, 1] - measured[:, 0]).mean()) if change else None,
                   second_effect=float((measured[:, 2] - measured[:, 0]).mean()) if change else None,
                   joint_effect=float((measured[:, 3] - measured[:, 0]).mean()) if change else None)


def study(family, directory, output):
    seal = design.lock()
    draws = {draw for draw in DRAWS if draw % STRIDE == OFFSET}
    expected = {(law, draw) for law in design.regimes(family) for draw in draws}
    seen, rows = set(), []
    partitions = design.SHARDS[family]
    for index in range(partitions):
        partition = set(DRAWS[index::partitions])
        if not partition.intersection(draws):
            continue
        path, = directory.rglob(f"{family}-{index}.jsonl.gz")
        _, records = verified_shard(path, seal)
        for row in records:
            key = row["regime"], row["draw"]
            if row["draw"] not in draws:
                continue
            if (row["family"] != family or key not in expected or key in seen or row["draw"] not in partition
                    or row["learner"]["spent"] != TOTAL or row["learner"]["blocked"]):
                raise ValueError("a paired action experiment has an invalid archived source draw")
            seen.add(key)
            rows.extend(compare(row))
    if seen != expected:
        raise ValueError("the paired action study needs the complete registered draw subset")
    output.mkdir(parents=True, exist_ok=True)
    write_csv(output / "draws.csv", rows)
    cells = []
    for law in design.regimes(family):
        for arm in ARMS:
            cohort = [row for row in rows if (row["regime"], row["arm"]) == (law, arm)]
            informative = [row for row in cohort if row["interaction"] is not None]
            cells.append(dict(family=family, regime=law, arm=arm, draws=len(cohort), informative=len(informative),
                              pair_nominated=sum(r["nominated"] == 3 for r in cohort), upgrades=sum(r["upgrade"] for r in cohort),
                              mean_abs_interaction=mean(abs(r["interaction"]) for r in informative) if informative else None,
                              missed_by_singles=sum(r["first_effect"] <= 0 and r["second_effect"] <= 0
                                                    and r["joint_effect"] > 0 for r in informative),
                              **{field: mean(r[field] for r in informative) if informative else None for field in
                                 ("interaction", "first_effect", "second_effect", "joint_effect")},
                              **{field: mean(r[field] for r in cohort) for field in ("released", "candidate", "fit_pairs",
                                 "ranking_cost", "fit_cost", "confirmation_cost", "assessment_cost")}))
    write_csv(output / "cells.csv", cells)
    write_csv(output / "paired.csv", list(released_lift(family, rows)))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--family", choices=design.WITNESSES, required=True)
    parser.add_argument("--input", type=Path, dest="directory", required=True)
    parser.add_argument("--output", type=Path, required=True)
    study(**vars(parser.parse_args()))
