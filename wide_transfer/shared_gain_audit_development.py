"""Compare simultaneous gain audits on the same randomized protected episodes."""

import argparse
from csv import DictReader
from itertools import product
from math import log
from pathlib import Path
from random import Random
from statistics import mean

import numpy as np

from confirmatory.study import write_csv
from online_split_audit import lower_mean
from online_study.learning import BET_FRACTIONS
from wide_transfer.trajectory_overlap_development import WORLDS, fit_bank
from wide_transfer.trajectory_screen_development import collect, follows, restore
from wide_transfer.verify_replanning import verify_replanning


ARMS = ("assigned_policy", "shared_trajectory")
LAWS = ("stationary", "dynamics", "objective")
DRAWS, SHARDS = range(1075800, 1075808), 4
BUDGETS, GAIN, ALPHA = (1024, 2048, 4096), .05, .02
MAX_CANDIDATES, SCREEN_RESETS, ASSESSMENT_RESETS = 6, 4, 32


class Audit:
    """Track an anytime bound for every fixed candidate under the same allocation."""

    def __init__(self, size, shared):
        self.samples = [[] for _ in range(size)]
        self.matches = [0] * size
        self.first = [None] * size
        self.wealth = np.zeros((size, len(BET_FRACTIONS)))
        self.cap = size if shared else 1
        self.tail = ALPHA / (len(ARMS) * size)

    def update(self, stamps, elapsed):
        threshold = -log(self.tail)
        for index, credit, matched in stamps:
            self.samples[index].append(credit / self.cap)
            self.matches[index] += matched
            self.wealth[index] += np.log(1 - BET_FRACTIONS + BET_FRACTIONS * credit / GAIN)
            if self.first[index] is None and np.logaddexp.reduce(self.wealth[index]) - log(len(BET_FRACTIONS)) > threshold:
                self.first[index] = elapsed

    def lower(self, index):
        return min(1., max(GAIN, self.cap * lower_mean(self.samples[index], self.tail)))

    def certified(self):
        return {index: self.lower(index) for index, time in enumerate(self.first) if time is not None}


def nominate(make, family, law, seed, bank, floor):
    if len(bank) <= MAX_CANDIDATES:
        return bank, 0, False
    choices = tuple(index for _ in range(SCREEN_RESETS) for index in range(len(bank)))
    samples = [[] for _ in bank]
    spent = 0
    for chosen, (trial, _) in zip(choices, collect(make, family, law, f"nominate:{seed}", bank, choices), strict=True):
        spent += 1 + len(trial.trace)
        if not floor <= trial.returned <= 1.:
            return [], spent, True
        samples[chosen].append(trial.returned)
    ordered = sorted(range(len(bank)), key=lambda index: (-mean(samples[index]), index))
    return [bank[index] for index in ordered[:MAX_CANDIDATES]], spent, False


def comparison(family, law, draw):
    make = WORLDS[family]
    seed = f"shared-gain-audit:{family}:{law}:{draw}"
    floor, horizon, identities, records = fit_bank(make, family, law, seed)
    if not 0 <= floor < 1:
        raise ValueError("the shared audit requires a fixed protected payout below one")
    source = [records[key] for key in identities]
    bank, screen_spent, screen_loss = nominate(make, family, law, seed, source, floor)
    size = len(bank)
    base = dict(family=family, regime=law, draw=draw, bank=len(source), candidates=size,
                horizon=horizon, screen_spent=screen_spent, screen_loss=screen_loss, minimum_excess=GAIN * (1. - floor))
    audits = [Audit(size, shared=index > 0) for index in range(len(ARMS))] if bank else []
    rng = Random(f"audit-assignment:{seed}")
    choices = tuple(rng.randrange(size) for _ in range(BUDGETS[-1] // 2)) if bank else ()
    trials = zip(choices, collect(make, family, law, f"audit:{seed}", bank, choices), strict=True)
    scores = {}
    spent = episodes = all_matches = losses = 0

    def assessment(index):
        if index not in scores:
            resets = (index,) * ASSESSMENT_RESETS
            values = [trial.returned for trial, _ in collect(make, family, law, f"assessment:{seed}", bank, resets)]
            scores[index] = mean(values), sum(value < floor for value in values)
        return scores[index]

    for budget in BUDGETS:
        while bank and not losses and spent + horizon + 1 <= budget:
            chosen, (trial, _) = next(trials)
            spent += 1 + len(trial.trace)
            episodes += 1
            if not floor <= trial.returned <= 1.:
                losses += 1
                break
            matched = [follows(restore(record, horizon), trial) for record in bank]
            if not matched[chosen]:
                raise ValueError("the recorded assignment did not follow its own trajectory")
            count = sum(matched)
            all_matches += count
            gain = (trial.returned - floor) / (1. - floor)
            audits[0].update(((chosen, gain, True),), spent)
            # The deterministic candidate's entire path has propensity count / size.
            audits[1].update(((i, gain * size / count if agrees else 0., agrees) for i, agrees in enumerate(matched)), spent)

        for index, arm in enumerate(ARMS):
            audit = audits[index] if audits else None
            certified = audit.certified() if audit is not None and not losses else {}
            policy = max(certified, key=certified.get, default=None)
            value, adverse = assessment(policy) if policy is not None else (floor, 0)
            yield dict(base, arm=arm, budget=budget, spent=spent, episodes=episodes, all_matches=all_matches,
                       audit_loss=losses, approved=len(certified), selected=policy,
                       selected_observations=len(audit.samples[policy]) if policy is not None else 0,
                       selected_matches=audit.matches[policy] if policy is not None else 0,
                       first=min((audit.first[key] for key in certified), default=None),
                       selected_bound=certified.get(policy, 0.) * (1. - floor),
                       assessed_value=value, assessment_losses=adverse)


def study(family, shard, output):
    verify_replanning()
    rows = [row for draw in DRAWS[shard::SHARDS] for law in LAWS for row in comparison(family, law, draw)]
    output.mkdir(parents=True, exist_ok=True)
    write_csv(output / "draws.csv", rows)


def summarize(directory, output):
    archive = {}
    for path in sorted(directory.rglob("draws.csv")):
        with path.open(newline="") as source:
            for row in DictReader(source):
                key = row["family"], row["regime"], int(row["draw"]), int(row["budget"]), row["arm"]
                if key in archive:
                    raise ValueError("a shared-audit assessment appears twice")
                if not 0 <= int(row["spent"]) <= int(row["budget"]) or not 0 <= int(row["approved"]) <= int(row["candidates"]):
                    raise ValueError("an audit violated its candidate or interaction budget")
                archive[key] = row
    if archive.keys() != set(product(WORLDS, LAWS, DRAWS, BUDGETS, ARMS)):
        raise ValueError("the complete matched shared-audit outcomes are required")
    comparisons = []
    for family, law, budget in product(WORLDS, LAWS, BUDGETS):
        cohorts = [[archive[family, law, draw, budget, arm] for draw in DRAWS] for arm in ARMS]
        observed = ("candidates", "spent", "episodes", "all_matches", "screen_loss", "audit_loss")
        if any(tuple(a[field] for field in observed) != tuple(b[field] for field in observed)
               for a, b in zip(*cohorts, strict=True)):
            raise ValueError("the paired tests did not see the same protected audit stream")
        base = dict(family=family, regime=law, budget=budget, draws=len(DRAWS),
                    episodes=sum(int(row["episodes"]) for row in cohorts[0]),
                    shared_matches=sum(int(row["all_matches"]) for row in cohorts[0]))
        points = []
        for arm, rows in zip(ARMS, cohorts, strict=True):
            reached = [int(row["first"]) for row in rows if row["first"]]
            values = [float(row["assessed_value"]) for row in rows]
            points.append(values)
            comparisons.append(dict(base, arm=arm, released=len(reached), average_first=mean(reached) if reached else None,
                                    certified=sum(int(row["approved"]) for row in rows), payout=mean(values),
                                    paid_losses=sum(int(row["audit_loss"]) + (row["screen_loss"] == "True") for row in rows),
                                    assessed_losses=sum(int(row["assessment_losses"]) for row in rows)))
        for row, values in zip(comparisons[-2:], points, strict=True):
            row["paired_gain_over_assigned"] = mean(new - old for old, new in zip(points[0], values, strict=True))
    output.mkdir(parents=True, exist_ok=True)
    write_csv(output / "cells.csv", comparisons)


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
    options = vars(parser.parse_args())
    if options.pop("operation") == "generate":
        study(**options)
    else:
        summarize(**options)
