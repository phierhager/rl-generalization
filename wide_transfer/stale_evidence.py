"""Reconcile confirmed reversal harm with the matched stationary release schedule."""

import argparse
from pathlib import Path
from statistics import mean

from confirmatory.study import file_hash, read_json, write_csv, write_json
from online_study.__main__ import read_records
from online_study.learning import Controller
from wide_transfer.panel import FAMILIES, kuhn_value
from wide_transfer.study import DRAW_BASE, DRAWS, panel_lock, ticket_at


CLOCK_START, CLOCK_END = 4609, 6144
BASELINE = FAMILIES["kuhn"].baseline


def matched_rows(directory):
    digest = panel_lock()
    cases = {}
    for path in sorted(directory.rglob("*.jsonl.gz")):
        rows = list(read_records(path))
        if read_json(path.with_suffix(".json")) != dict(sha256=file_hash(path), lock=digest, rows=len(rows)):
            raise ValueError(f"unverified first-panel shard: {path.name}")
        for row in rows:
            if row["family"] != "kuhn":
                raise ValueError("the matched reversal analysis uses only Kuhn")
            if row["regime"] not in ("objective", "stationary"):
                continue
            group = cases.setdefault(row["draw"], {})
            if row["regime"] in group:
                raise ValueError("duplicate matched draw")
            group[row["regime"]] = row
    if set(cases) != set(range(DRAW_BASE, DRAW_BASE + DRAWS)) or any(len(pair) != 2 for pair in cases.values()):
        raise ValueError("the matched reversal analysis is missing registered draws")
    return cases


def lease_overlap(start, end):
    return max(0, min(CLOCK_END, end) - max(CLOCK_START, start))


def replay(pairs):
    rows = []
    for draw, pair in sorted(pairs.items()):
        old, reversed_ = pair["stationary"], pair["objective"]
        switch = old["switch"]
        if switch != reversed_["switch"] or old["assessment"]["initial"] != reversed_["assessment"]["initial"]:
            raise ValueError("matched runs disagreed before the hidden reversal")
        trained = old["learner"]
        values = {}
        for ticket in trained["tickets"]:
            key = ticket["policy"]
            if key not in values:
                controller = Controller.restore(trained["records"][key], FAMILIES["kuhn"].horizon)
                stable = kuhn_value(controller, "stationary")
                changed = kuhn_value(controller, "objective")
                if abs(stable + changed - 1.0) > 1e-12:
                    raise ValueError("the exact values violated the opposed payoff identity")
                values[key] = stable
        vulnerable_clock = sum(lease_overlap(ticket["start"], ticket["end"]) for ticket in trained["tickets"]
                               if values[ticket["policy"]] > BASELINE + 1e-12)
        at_switch = ticket_at(trained["tickets"], switch)
        # A lease begun at the switch might use audit evidence from the changed law.
        started_before = any(t["start"] < switch < t["end"] for t in trained["tickets"])
        unavoidable = started_before and at_switch is not None and values[at_switch] > BASELINE + 1e-12

        measured = reversed_["mechanism"]["risk"]
        confirmed = any(item["risk"] == "harm" for item in measured)
        harmful_pure = {item["policy"] for item in measured
                        if item["regime"] == "objective" and item["offset"] == 0 and item["risk"] == "harm"}
        learner = reversed_["learner"]
        accepted = [cycle for cycle in learner["cycles"] if cycle["proof"]["bound"] > 0]
        kinds = set()
        for cycle, ticket in zip(accepted, learner["tickets"], strict=True):
            if cycle["policy"] != ticket["policy"]:
                raise ValueError("the certificate and lease histories diverged")
            if ticket["policy"] not in harmful_pure or min(ticket["end"], reversed_["cutoff"]) <= max(
                    switch, ticket["start"]):
                continue
            if cycle["finish"] <= switch:
                kinds.add("before_change")
            elif cycle["start"] < switch:
                kinds.add("cycle_crosses_change")
            else:
                kinds.add("after_change")
        if unavoidable and not confirmed:
            raise ValueError("a positive stationary crossed lease was missing from measured harm")
        rows.append(dict(draw=draw, switch=switch, vulnerable_clock=vulnerable_clock / (CLOCK_END - CLOCK_START),
                         unavoidable=unavoidable, confirmed=confirmed,
                         harms_with_prior_certificate="before_change" in kinds,
                         harms_with_crossed_cycle="cycle_crosses_change" in kinds,
                         harms_with_post_change_cycle="after_change" in kinds,
                         harms_in_mixed_episode=any(item["risk"] == "harm" and item["offset"] > 0 for item in measured)))
    return rows


def report(directory, output):
    rows = replay(matched_rows(directory))
    summary = dict(draws=len(rows), vulnerable_clock=mean(row["vulnerable_clock"] for row in rows))
    for field in ("unavoidable", "confirmed", "harms_with_prior_certificate", "harms_with_crossed_cycle",
                  "harms_with_post_change_cycle", "harms_in_mixed_episode"):
        summary[field] = sum(row[field] for row in rows)
    output.mkdir(parents=True, exist_ok=True)
    write_csv(output / "matched.csv", rows)
    write_json(output / "summary.json", summary)
    print(summary)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    report(args.input, args.output)
