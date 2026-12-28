"""Measure release availability over the exact support of the registered clock."""

import argparse
from importlib import import_module
from math import log, sqrt
from pathlib import Path
from statistics import mean

from confirmatory.study import write_csv
from wide_transfer.certified_feedback_switch_study import DRAWS
from wide_transfer.continual_evaluation import EARLY, RECOVERY
from wide_transfer.monitored_stage_counts import checkpoint_history, verified_family
from wide_transfer.study import ticket_at


def intervals(tickets, first, stop):
    relevant = [ticket for ticket in tickets if ticket["start"] < stop and ticket["end"] > first]
    times = {first, stop}
    for ticket in relevant:
        times.update((max(first, ticket["start"]), min(stop, ticket["end"])))
    ordered = sorted(times)
    return [(start, end, ticket_at(relevant, start)) for start, end in zip(ordered, ordered[1:])]


def summarize(row, floor):
    tickets, clock = row["learner"]["tickets"], row["clock"]
    first, stop = row["switch"] + EARLY, row["cutoff"] + 1
    window_length = stop - first
    if window_length != RECOVERY - EARLY + 1 or not first <= clock["time"] < stop:
        raise ValueError("the sample falls outside the registered clock window")
    if clock["policy"] != ticket_at(tickets, clock["time"]):
        raise ValueError("the recorded clock uses a different release")
    if any(ticket["end"] < ticket["start"] or ticket["policy"] not in row["learner"]["records"] for ticket in tickets):
        raise ValueError("the certificate history has missing or invalid intervals")
    checkpoints = checkpoint_history(row, floor)
    scores = {}
    for policy, payout in (*checkpoints.values(), (clock["policy"], clock["value"])):
        if scores.setdefault(policy, payout) != payout or not floor <= payout <= 1 or (policy is None and payout != floor):
            raise ValueError("the assessment changed for the same fixed controller and law")

    live = [(start, end, policy) for start, end, policy in intervals(tickets, first, stop) if policy is not None]
    live_count = sum(end - start for start, end, _ in live)
    first_live = live[0][0] if live else stop
    unassessed = sum(end - start for start, end, policy in live if policy not in scores)
    scored = sum((end - start) * (scores[policy] - floor) for start, end, policy in live if policy in scores)
    normalized_score = scored / (window_length * (1 - floor))
    feasible = (row["attainable_oracle"]["lower"] - floor) / (1 - floor)
    if not 0 <= feasible <= 1:
        raise ValueError("the registered comparator is outside the normalized range")
    return dict(family=row["family"], regime=row["regime"], draw=row["draw"],
                availability=live_count / window_length, sampled_live=int(clock["policy"] is not None),
                delay_before_first=(first_live - first) / window_length,
                gaps_after_first=(stop - first_live - live_count) / window_length,
                no_live=not live, live_at_cutoff=checkpoints[RECOVERY][0] is not None,
                assessed_fraction=(live_count - unassessed) / window_length,
                payout_fraction_lower_point=normalized_score,
                payout_fraction_upper_point=normalized_score + unassessed / window_length,
                oracle_witness_gain=feasible, sampled_gain=(clock["value"] - floor) / (1 - floor))


def report(registration, family, raw, output):
    groups = verified_family(registration, DRAWS, family, raw, summarize)
    alpha = .05 / (2 * len(groups))
    rows, cells = [], []
    for regime, group in groups.items():
        rows.extend(sorted(group, key=lambda row: row["draw"]))
        fields = {field: mean(row[field] for row in group) for field in group[0] if field not in ("family", "regime", "draw")}
        record = dict(family=family, regime=regime, draws=len(group), **fields)
        for threshold in (.8, .9):
            margin = mean(threshold * row["oracle_witness_gain"] - row["availability"] for row in group)
            penalty = (1 + threshold) * sqrt(log(1 / alpha) / (2 * len(group)))
            target = int(threshold * 100)
            record[f"availability_shortfall_lower_{target}"] = margin - penalty
            record[f"availability_shortfall_{target}"] = margin > penalty
        cells.append(record)
    output.mkdir(parents=True, exist_ok=True)
    write_csv(output / "draws.csv", rows)
    write_csv(output / "cells.csv", cells)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--registration", required=True)
    parser.add_argument("--family", required=True)
    parser.add_argument("--input", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    report(import_module(args.registration), args.family, args.input, args.output)
