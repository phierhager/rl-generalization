"""Predict confirmation time from evidence earned per protected interaction."""

import argparse
from csv import DictReader
from itertools import product
from math import log
from pathlib import Path
from statistics import mean

import numpy as np

from confirmatory.study import write_csv
from online_study.learning import BET_FRACTIONS
from wide_transfer.centered_switch_development import (ARMS, CHECKPOINTS, DRAWS, FIT, LAWS, SHARDS, WORLDS,
                                                        Evidence, candidates, centers, contrasts, group, restore)
from wide_transfer.verify_replanning import verify_replanning


SCORES = ("trigger_rate", "mean_credit", "quadratic_growth", "log_growth")
LIMIT = CHECKPOINTS[-1]


def growth_rates(credits, interactions):
    bets = BET_FRACTIONS
    if not credits or interactions <= 0:
        return dict.fromkeys(SCORES, None)
    values = np.asarray(credits, dtype=float)
    frequency = len(values) / interactions
    average = values.mean()
    second = np.square(values).mean()
    return dict(trigger_rate=frequency * np.log1p(bets),
                mean_credit=frequency * np.log1p(bets * average),
                quadratic_growth=frequency * (bets * average - np.square(bets) * second / 2),
                log_growth=np.log1p(values[:, None] * bets).sum(axis=0) / interactions)


def expected_crossing(rates, limit=LIMIT):
    if rates is None:
        return None
    threshold = Evidence().threshold

    def projected(elapsed):
        return np.logaddexp.reduce(elapsed * rates) - log(len(rates))

    if projected(limit) <= threshold:
        return None
    low, high = 0, limit
    while high - low > 1:
        midpoint = (low + high) // 2
        if projected(midpoint) > threshold:
            high = midpoint
        else:
            low = midpoint
    return high


def pilot(family, law, draw):
    make = WORLDS[family]
    seed = f"centered-switch:{family}:{draw}"
    bank, loss, floor, horizon, _ = candidates(family, draw)
    if loss or len(bank) < 2:
        return 0, [[] for _ in ARMS]
    policies = [restore(record, horizon) for record in bank]
    stream = list(contrasts(make, family, law, f"pilot:{seed}", bank, policies, floor, horizon, FIT))
    if len(stream) < 2 or any(gain is None for _, _, _, gain in stream):
        return 0, [[] for _ in ARMS]
    first = [row for row in stream if row[0] <= FIT // 2]
    second = [row for row in stream if row[0] > FIT // 2]
    if len(second) < 2:
        return 0, [[] for _ in ARMS]
    pooled, by_group = centers(first, horizon)
    elapsed = second[-1][0] - second[0][0]
    credits = [[] for _ in ARMS]
    for _, prefix, branch, gain in second[1:]:
        if prefix is None:
            continue
        forecasts = (0., .5, pooled, by_group.get(group(prefix, horizon), pooled))
        sign = 1 if branch else -1
        for values, center in zip(credits, forecasts, strict=True):
            values.append(sign * (gain - center))
    return elapsed, credits


def forecasts(family, shard, output):
    verify_replanning()
    rows = []
    for draw, law in product(DRAWS[shard::SHARDS], LAWS):
        elapsed, credits = pilot(family, law, draw)
        for arm, values in zip(ARMS, credits, strict=True):
            for name, rates in growth_rates(values, elapsed).items():
                time = expected_crossing(rates)
                rows.append(dict(family=family, regime=law, draw=draw, arm=arm, score=name,
                                 pilot_interactions=elapsed, disagreements=len(values), predicted_crossing=time))
    output.mkdir(parents=True, exist_ok=True)
    write_csv(output / "forecasts.csv", rows)


def source_rows(directory, filename, suffix):
    rows = {}
    for path in sorted(directory.rglob(filename)):
        with path.open(newline="") as handle:
            for row in DictReader(handle):
                if "budget" in row and int(row["budget"]) != LIMIT:
                    continue
                identity = row["family"], row["regime"], int(row["draw"]), row["arm"], *suffix(row)
                if identity in rows:
                    raise ValueError("a certificate-time predictor or outcome was duplicated")
                rows[identity] = row
    return rows


def report(predictions, outcomes, output):
    predicted = source_rows(predictions, "forecasts.csv", lambda row: (row["score"],))
    assessed = source_rows(outcomes, "draws.csv", lambda _: ())
    if predicted.keys() != set(product(WORLDS, LAWS, DRAWS, ARMS, SCORES)) or assessed.keys() != set(product(WORLDS, LAWS, DRAWS, ARMS)):
        raise ValueError("the complete independently timed audit archive is required")
    report_rows = []
    for family, law, arm, score in product(WORLDS, LAWS, ARMS, SCORES):
        guesses, events = [], []
        for draw in DRAWS:
            estimate = predicted[family, law, draw, arm, score]["predicted_crossing"]
            actual = assessed[family, law, draw, arm]["relative_proof"]
            guesses.append(int(estimate) if estimate else LIMIT + 1)
            events.append(int(actual) if actual else LIMIT + 1)
        for budget in CHECKPOINTS:
            flags = [(estimate <= budget, elapsed <= budget) for estimate, elapsed in zip(guesses, events, strict=True)]
            report_rows.append(dict(family=family, regime=law, arm=arm, score=score, draws=len(events), budget=budget,
                                    predicted=sum(flag for flag, _ in flags), actual=sum(flag for _, flag in flags),
                                    true_positive=sum(a and b for a, b in flags),
                                    false_positive=sum(a and not b for a, b in flags),
                                    missed=sum(b and not a for a, b in flags),
                                    mean_capped_time_error=mean(abs(min(estimate, budget + 1) - min(elapsed, budget + 1))
                                                                for estimate, elapsed in zip(guesses, events, strict=True))))
    output.mkdir(parents=True, exist_ok=True)
    write_csv(output / "cells.csv", report_rows)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="operation", required=True)
    generate = commands.add_parser("forecast")
    generate.add_argument("--family", choices=WORLDS, required=True)
    generate.add_argument("--shard", type=int, choices=range(SHARDS), required=True)
    generate.add_argument("--output", type=Path, required=True)
    summarize = commands.add_parser("summarize")
    summarize.add_argument("--predictions", type=Path, required=True)
    summarize.add_argument("--outcomes", type=Path, required=True)
    summarize.add_argument("--output", type=Path, required=True)
    options = vars(parser.parse_args())
    if options.pop("operation") == "forecast":
        forecasts(**options)
    else:
        report(**options)
