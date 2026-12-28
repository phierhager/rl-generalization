"""Attribute lost live leases using the complete registered pre-edit histories."""

import argparse
from pathlib import Path
from statistics import mean

from confirmatory.study import file_hash, read_json, write_csv
from online_split_audit import BET_FRACTIONS
from online_study.__main__ import read_records
from online_study.learning import ALPHA
from wide_transfer.continual_evaluation import TOTAL
from wide_transfer.evidence_budget import BUDGET
from wide_transfer.live_response_learner import ATTEMPT_OFFSET
from wide_transfer.live_response_panel import FAMILIES, regimes
from wide_transfer.live_response_study import DRAW_BASE, DRAWS, lock
from wide_transfer.study import ticket_at


STOP_STAGES = ("guard", "pulse", "distribution", "return", "envelope")


def analytic_margin(values, floor, attempt):
    # A single term from the same nonnegative betting mixture gives a conservative lower bound.
    if not values or min(values) < floor or max(values) <= floor:
        return 0.0
    bet = float(min(BET_FRACTIONS))
    tail = ALPHA / (2 * attempt * (attempt + 1))
    return (max(values) - floor) * tail * bet * (1 - bet) ** (len(values) - 1) / (2 * len(BET_FRACTIONS))


def describe(row, floor):
    learned, edit = row["learner"], row["switch"]
    tickets = [ticket for ticket in learned["tickets"] if BUDGET.initial <= ticket["start"] < edit]
    stops = [event for event in learned["alarms"] if BUDGET.initial <= event["time"] < edit and event["stage"] in STOP_STAGES]
    first_stop = min(stops, key=lambda e: e["time"], default=None)
    last_stop = max(stops, key=lambda e: e["time"], default=None)
    renewals = [cycle for cycle in learned["cycles"] if cycle.get("renewal") and BUDGET.initial <= cycle["start"]
                and cycle["finish"] < edit]
    all_returns = [event for event in stops if event["stage"] == "return"]
    zero_windows, positive_windows = 0, 0
    for event in all_returns:
        matching = [ticket for ticket in tickets if ticket["end"] == event["time"]]
        if len(matching) != 1:
            raise ValueError("a pre-edit return alarm has no unique completed lease")
        values = matching[0]["returns"]
        # The exact attempt can only be smaller than this conservative bound over the interaction cap.
        if max(values) > floor:
            positive_windows += 1
            if analytic_margin(values, floor, ATTEMPT_OFFSET + TOTAL) <= 0:
                raise ValueError("positive renewal evidence has an invalid numerical bound")
        else:
            zero_windows += 1
    active = ticket_at(tickets, edit - 1)
    return dict(family=row["family"], regime=row["regime"], draw=row["draw"], initially_certified=learned["initial"] is not None,
                deployed=bool(tickets), active_before_edit=active is not None,
                first_stop=first_stop["stage"] if first_stop else None, last_stop=last_stop["stage"] if last_stop else None,
                first_stop_delay=first_stop["time"] - BUDGET.initial if first_stop else None,
                renewals=len(renewals), accepted_repair=sum(bool(cycle.get("bank") and cycle["proof"]["bound"] > 0)
                                                          for cycle in learned["cycles"] if BUDGET.initial <= cycle["start"]
                                                          and cycle["finish"] < edit),
                zero_return_windows=zero_windows, positive_return_windows=positive_windows,
                active_ticks=sum(min(ticket["end"], edit) - ticket["start"] for ticket in tickets))


def report(family, directory, output):
    modes, seal = regimes(family), lock()
    rows, seen = [], set()
    expected = {(family, mode, draw) for draw in range(DRAW_BASE, DRAW_BASE + DRAWS) for mode in modes}
    for path in sorted(directory.rglob("*.jsonl.gz")):
        records = list(read_records(path))
        if read_json(path.with_suffix(".json")) != dict(sha256=file_hash(path), lock=seal, rows=len(records)):
            raise ValueError(f"source shard failed verification: {path.name}")
        for record in records:
            identity = record["family"], record["regime"], record["draw"]
            if identity not in expected or identity in seen:
                raise ValueError(f"unexpected or duplicate registered draw: {identity}")
            seen.add(identity)
            rows.append(describe(record, FAMILIES[family].baseline))
    if seen != expected:
        raise ValueError(f"registered pre-edit records incomplete, {len(expected - seen)} absent")

    cells = []
    for mode in modes:
        group = [row for row in rows if row["regime"] == mode]
        delays = [row["first_stop_delay"] for row in group if row["first_stop_delay"] is not None]
        cell = dict(family=family, regime=mode, draws=len(group), mean_first_stop_delay=mean(delays) if delays else None,
                    mean_active_ticks=mean(row["active_ticks"] for row in group))
        for key in ("initially_certified", "deployed", "active_before_edit", "renewals", "accepted_repair",
                    "zero_return_windows", "positive_return_windows"):
            cell[key] = sum(row[key] for row in group)
        for stage in STOP_STAGES:
            cell[f"first_{stage}"] = sum(row["first_stop"] == stage for row in group)
            cell[f"last_{stage}"] = sum(row["last_stop"] == stage for row in group)
        cells.append(cell)
    output.mkdir(parents=True, exist_ok=True)
    write_csv(output / "draws.csv", sorted(rows, key=lambda row: (row["regime"], row["draw"])))
    write_csv(output / "renewal-stages.csv", cells)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--family", choices=("bin_pack", "breakout"), required=True)
    parser.add_argument("--input", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    report(args.family, args.input, args.output)
