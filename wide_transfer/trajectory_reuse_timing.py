"""Measure how quickly shared protected logs can certify fixed proposals."""

import argparse
from itertools import product
from math import log
from pathlib import Path
from random import Random
from statistics import mean

import numpy as np
from scipy.special import logsumexp

from confirmatory.study import write_csv
from online_study.learning import BET_FRACTIONS
from wide_transfer.trajectory_overlap_development import REGIMES, WORLDS, fit_bank, matching
from wide_transfer.trajectory_screen_development import collect


DRAWS = range(1055200, 1055208)
SHARDS = 4
LOG_BUDGET = 8192
RESETS = 32
CAP = 2.0
ARMS = ("direct", "overlap")
TARGETS = (.10, .80)


def audit(logs, selected, records, floor):
    n = len(records)
    targets = np.asarray(TARGETS)[:, None, None]
    bets = np.asarray(BET_FRACTIONS)[None, None, :]
    log_wealth = [np.zeros((len(TARGETS), n, len(BET_FRACTIONS))) for _ in ARMS]
    threshold = -log(.05 / (len(ARMS) * len(TARGETS) * n))
    picks = {}
    spent = 0
    for index, ((trial, horizon), source) in enumerate(zip(logs, selected, strict=True), 1):
        spent += 1 + len(trial.trace)
        agreements = np.asarray(matching(records, trial, horizon))
        if not agreements[source] or not floor <= trial.returned <= 1:
            raise ValueError("the protected logger failed an action replay or payout check")
        gain = (trial.returned - floor) / (1 - floor)
        weighted = gain * min(CAP, n / agreements.sum()) * agreements
        log_wealth[0][:, source:source + 1] += np.log1p(bets * (gain / targets - 1))
        log_wealth[1] += np.log1p(bets * (weighted[None, :, None] / targets - 1))
        for arm, values in zip(ARMS, log_wealth, strict=True):
            evidence = logsumexp(values, axis=-1) - log(len(BET_FRACTIONS))
            for target, scores in zip(TARGETS, evidence, strict=True):
                best = int(np.argmax(scores))
                if scores[best] >= threshold and (arm, target) not in picks:
                    picks[arm, target] = best, index, spent
    return picks, spent


def compare(make, family, mode, draw):
    seed = f"reuse-timing:{family}:{draw}"
    floor, horizon, identities, bank = fit_bank(make, family, mode, seed)
    records = [bank[key] for key in identities]
    count = LOG_BUDGET // (horizon + 1) if records else 0
    random = Random(f"logger:{seed}")
    assignments = tuple(random.randrange(len(records)) for _ in range(count))
    logs = collect(make, family, mode, seed, records, assignments)
    picks, spent = audit(logs, assignments, records, floor) if records else ({}, 0)
    if spent > LOG_BUDGET:
        raise ValueError("the logger exceeded its shared interaction budget")

    assessed = {}
    for arm, target in product(ARMS, TARGETS):
        picked, episodes, interactions = picks.get((arm, target), (None, count, spent))
        if picked is not None and picked not in assessed:
            assessment = collect(make, family, mode, f"validation:{seed}", records, (picked,) * RESETS)
            assessed[picked] = mean(trial.returned for trial, _ in assessment)
        yield dict(family=family, regime=mode, draw=draw, arm=arm, target=target, candidates=len(records),
                   approved=picked is not None, episodes=episodes, interactions=interactions,
                   value=assessed.get(picked, floor))


def study(family, shard, output):
    rows = [r for draw, mode in product(DRAWS[shard::SHARDS], REGIMES) for r in compare(WORLDS[family], family, mode, draw)]
    cells = []
    for mode, arm, target in product(REGIMES, ARMS, TARGETS):
        group = [r for r in rows if (r["regime"], r["arm"], r["target"]) == (mode, arm, target)]
        cells.append(dict(family=family, regime=mode, arm=arm, target=target, draws=len(group),
                          approved=sum(r["approved"] for r in group),
                          **{field: mean(r[field] for r in group) for field in ("episodes", "interactions", "value")}))
    output.mkdir(parents=True, exist_ok=True)
    write_csv(output / "draws.csv", rows)
    write_csv(output / "trajectory-reuse-timing.csv", cells)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--family", choices=WORLDS, required=True)
    parser.add_argument("--shard", type=int, choices=range(SHARDS), required=True)
    parser.add_argument("--output", type=Path, required=True)
    study(**vars(parser.parse_args()))
