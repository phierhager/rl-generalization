"""Reduce randomized branch variance with a predictable common payout forecast."""

import argparse
from csv import DictReader
from functools import cache
from itertools import product
from math import log
from pathlib import Path
from statistics import mean, pvariance

import numpy as np

from confirmatory.study import write_csv
from online_study.learning import BET_FRACTIONS
from wide_transfer.contextual_switch_development import CHECKPOINTS, FIT, contrasts, ranked_pair
from wide_transfer.shared_gain_audit_development import ASSESSMENT_RESETS, GAIN, LAWS, WORLDS
from wide_transfer.trajectory_overlap_development import fit_bank
from wide_transfer.trajectory_screen_development import collect, restore
from wide_transfer.verify_replanning import verify_replanning


ARMS = ("retreat_center", "midrange_center", "pooled_center", "context_center")
DRAWS, SHARDS = range(1076500, 1076508), 4
ALPHA, PRIOR = .02, 8


class Evidence:
    """Track a nonnegative betting mixture and its first crossing."""

    def __init__(self, absolute=False):
        self.threshold = -log(ALPHA / (len(ARMS) + 1))
        self.log_wealth = np.zeros(len(BET_FRACTIONS))
        self.samples = []
        self.time = None
        self.absolute = absolute

    def add(self, credit, elapsed):
        ratio = credit / GAIN if self.absolute else 1 + credit
        self.log_wealth += np.log1p(BET_FRACTIONS * (ratio - 1))
        self.samples.append(credit)
        if self.time is None and np.logaddexp.reduce(self.log_wealth) - log(len(BET_FRACTIONS)) > self.threshold:
            self.time = elapsed


def group(prefix, horizon):
    return prefix.actions, 4 * prefix.age // horizon


def centers(history, horizon):
    blocks, samples = {}, []
    for _, prefix, _, gain in history:
        if prefix is None or gain is None:
            continue
        samples.append(gain)
        blocks.setdefault(group(prefix, horizon), []).append(gain)
    pooled = mean(samples) if samples else .5
    checked = {key: (sum(values) + PRIOR * pooled) / (len(values) + PRIOR) for key, values in blocks.items()}
    return pooled, checked


def assessment(make, family, law, seed, bank):
    results = []
    for index in range(2):
        assignment = (index,) * ASSESSMENT_RESETS
        values = tuple(trial.returned for trial, _ in collect(make, family, law, seed, bank, assignment))
        results.append(values)
    return results


@cache
def candidates(family, draw):
    make = WORLDS[family]
    seed = f"centered-switch:{family}:{draw}"
    floor, horizon, identities, records = fit_bank(make, family, "stationary", seed)
    bank, screen_loss = ranked_pair(make, family, "stationary", seed, [records[key] for key in identities], floor)
    if draw % 2:
        bank.reverse()
    return tuple(bank), screen_loss, floor, horizon, len(identities)


def comparison(family, law, draw):
    make = WORLDS[family]
    seed = f"centered-switch:{family}:{draw}"
    bank, screen_loss, floor, horizon, available = candidates(family, draw)
    source = dict(family=family, regime=law, draw=draw, flipped=bool(draw % 2), options=available)
    paid, learned, trials = ((floor,), (floor,)), [], []
    if len(bank) == 2:
        policies = [restore(record, horizon) for record in bank]
        learned = list(contrasts(make, family, law, f"pilot:{seed}", bank, policies, floor, horizon, FIT))
        if not any(gain is None for _, _, _, gain in learned):
            trials = list(contrasts(make, family, law, f"test:{seed}", bank, policies, floor, horizon, CHECKPOINTS[-1]))
            paid = assessment(make, family, law, f"assess:{seed}", bank)
    pooled, conditional = centers(learned, horizon)
    estimate = [mean(rewards) for rewards in paid]
    pilot_loss = int(screen_loss) + sum(gain is None for _, _, _, gain in learned)
    for budget in CHECKPOINTS:
        used = [row for row in trials if row[0] <= budget]
        base = Evidence(absolute=True)
        arms = [Evidence() for _ in ARMS]
        for elapsed, prefix, branch, gain in used:
            if gain is None:
                continue
            if branch == 0:
                base.add(gain, elapsed)
            if prefix is None:
                continue
            forecasts = (0., .5, pooled, conditional.get(group(prefix, horizon), pooled))
            sign = 1 if branch else -1
            for evidence, center in zip(arms, forecasts, strict=True):
                evidence.add(sign * (gain - center), elapsed)
        lost = pilot_loss + sum(gain is None for _, _, _, gain in used)
        for name, evidence in zip(ARMS, arms, strict=True):
            base_live = not lost and base.time is not None
            switch = base_live and evidence.time is not None
            yield dict(source, budget=budget, arm=name, audit_interactions=used[-1][0] if used else 0,
                       disagreements=len(evidence.samples), contrast=2 * mean(evidence.samples) if evidence.samples else None,
                       variance=pvariance(evidence.samples) if len(evidence.samples) > 1 else None,
                       incumbent_proof=base.time if base_live else None, relative_proof=evidence.time if not lost else None,
                       first_switch=max(base.time, evidence.time) if switch else None,
                       pooled_forecast=pooled, predicted_groups=len(conditional), audit_losses=lost,
                       prospective_gain=estimate[1] - estimate[0],
                       released_payout=estimate[int(switch)] if base_live else floor,
                       assessed_losses=sum(reward < floor for reward in paid[int(switch)]) if base_live else 0)


def study(family, shard, output):
    verify_replanning()
    rows = [row for draw in DRAWS[shard::SHARDS] for law in LAWS for row in comparison(family, law, draw)]
    output.mkdir(parents=True, exist_ok=True)
    write_csv(output / "draws.csv", rows)


def summarize(directory, output):
    data = {}
    for path in sorted(directory.rglob("draws.csv")):
        with path.open(newline="") as handle:
            for row in DictReader(handle):
                identity = row["family"], row["regime"], int(row["draw"]), int(row["budget"]), row["arm"]
                if identity in data or not 0 <= int(row["audit_interactions"]) <= identity[3]:
                    raise ValueError("duplicate centered audit or unregistered interaction budget")
                data[identity] = row
    if data.keys() != set(product(WORLDS, LAWS, DRAWS, CHECKPOINTS, ARMS)):
        raise ValueError("the centered audit report requires every registered stream")
    output_rows = []
    for family, law, budget in product(WORLDS, LAWS, CHECKPOINTS):
        cohorts = [[data[family, law, draw, budget, arm] for arm in ARMS] for draw in DRAWS]
        shared = ("audit_interactions", "incumbent_proof", "disagreements", "prospective_gain", "audit_losses")
        if any(len({tuple(row[key] for key in shared) for row in cohort}) != 1 for cohort in cohorts):
            raise ValueError("the four scores did not see the same outcome stream")
        for arm, rows in zip(ARMS, zip(*cohorts, strict=True), strict=True):
            powered = [int(row["first_switch"]) for row in rows if row["first_switch"]]
            estimated = [float(row["variance"]) for row in rows if row["variance"]]
            output_rows.append(dict(family=family, regime=law, budget=budget, arm=arm, draws=len(rows),
                                    relative_proofs=sum(bool(row["relative_proof"]) for row in rows), switches=len(powered),
                                    first_switch_average=mean(powered) if powered else None,
                                    variance_draws=len(estimated), mean_contrast_variance=mean(estimated) if estimated else None,
                                    expected_payout=mean(float(row["released_payout"]) for row in rows),
                                    audit_losses=sum(int(row["audit_losses"]) for row in rows),
                                    assessed_losses=sum(int(row["assessed_losses"]) for row in rows)))
    output.mkdir(parents=True, exist_ok=True)
    write_csv(output / "cells.csv", output_rows)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="command", required=True)
    generate = commands.add_parser("generate")
    generate.add_argument("--family", choices=WORLDS, required=True)
    generate.add_argument("--shard", type=int, choices=range(SHARDS), required=True)
    generate.add_argument("--output", type=Path, required=True)
    query = commands.add_parser("summarize")
    query.add_argument("--input", type=Path, dest="directory", required=True)
    query.add_argument("--output", type=Path, required=True)
    options = vars(parser.parse_args())
    if options.pop("command") == "generate":
        study(**options)
    else:
        summarize(**options)
