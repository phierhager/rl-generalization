"""Trace the transfer stages and bound shortfall to independent feasible controls."""

import argparse
from csv import DictReader
from pathlib import Path
from statistics import mean

from confirmatory.study import file_hash, read_json, write_csv
from online_split_audit import lower_mean
from online_study.__main__ import read_records
from wide_transfer.continual_evaluation import EARLY, RECOVERY, TOTAL
from wide_transfer.live_response_panel import FAMILIES, regimes
from wide_transfer.live_response_study import DRAW_BASE, DRAWS, lock
from wide_transfer.live_response_witness import DRAWS as WITNESS_DRAWS
from wide_transfer.study import ticket_at, upper_binomial


ALPHA = 0.05
QUALIFIED = tuple(family for family, spec in FAMILIES.items() if spec.qualified)
CELLS = sum(len(regimes(family)) for family in QUALIFIED)
ALARMS = {"pulse", "guard", "distribution", "return", "envelope"}


def frozen_records(directory, families):
    modes = {(family, regime) for family in families for regime in regimes(family)}
    return verified_draws(directory, modes, range(DRAW_BASE, DRAW_BASE + DRAWS), lock())


def verified_draws(directory, modes, draw_ids, seal):
    expected = {(family, mode, draw) for family, mode in modes for draw in draw_ids}
    groups = {mode: [] for mode in modes}
    seen = set()
    for path in sorted(directory.rglob("*.jsonl.gz")):
        rows = list(read_records(path))
        if read_json(path.with_suffix(".json")) != dict(sha256=file_hash(path), lock=seal, rows=len(rows)):
            raise ValueError(f"source shard failed verification: {path.name}")
        for row in rows:
            key = row["family"], row["regime"], row["draw"]
            if key not in expected or key in seen:
                raise ValueError(f"unexpected held-out identity: {key}")
            learned = row["learner"]
            if learned["spent"] != TOTAL or learned["blocked"]:
                raise ValueError(f"held-out identity exceeds the interaction or action budget: {key}")
            groups[key[:2]].append(describe(row))
            seen.add(key)
    if seen != expected:
        raise ValueError(f"incomplete held-out cohort, missing {len(expected - seen)} draws")
    return groups


def witness_returns(directory, families):
    floors = {(family, mode): FAMILIES[family].baseline for family in families for mode in regimes(family)}
    return verified_witness(directory, floors, WITNESS_DRAWS)


def verified_witness(directory, floors, draw_ids):
    families = {family for family, _ in floors}
    seen = {}
    for path in sorted(directory.rglob("draws.csv")):
        with path.open(newline="") as handle:
            for row in DictReader(handle):
                family, mode, draw = row["family"], row["regime"], int(row["draw"])
                identity = family, mode, draw
                if family not in families:
                    continue
                value = float(row["value"])
                key = family, mode
                if identity in seen or key not in floors or draw not in draw_ids or not floors[key] <= value <= 1:
                    raise ValueError(f"unexpected feasible comparison identity or outcome: {identity}")
                seen[identity] = value
    groups = {key: [] for key in floors}
    for (family, mode), group in groups.items():
        for draw in draw_ids:
            if (family, mode, draw) not in seen:
                raise ValueError(f"missing independently feasible comparison: {family}/{mode}/{draw}")
            group.append(seen[family, mode, draw])
    return groups


def describe(row):
    learned, stages, checkpoints = row["learner"], row["mechanism"], row["checkpoints"]
    stationary = row["regime"] == "stationary"
    switch, cutoff = row["switch"], row["cutoff"]
    before = ticket_at(learned["tickets"], switch - 1)
    postedit = [event for event in learned["alarms"] if event["stage"] in ALARMS and switch < event["time"] <= cutoff]
    event = min(postedit, key=lambda alarm: alarm["time"], default=None)
    repairs = [cycle for cycle in learned["cycles"] if cycle.get("bank") and switch <= cycle["start"] <= cycle["finish"] <= cutoff]
    positive = [cycle for cycle in repairs if cycle["proof"]["bound"] > 0]
    snapshot = checkpoints["initial" if stationary else str(RECOVERY)]
    initial = stages["initial"] or {}
    repair = stages["repair"] or {}
    return dict(fit_reward=initial.get("goals", 0) > 0, offered_bank=initial.get("bank_value"),
                screened_candidate=initial.get("selected_value"), initial_certificate=learned["initial"] is not None,
                available_before=before is not None, alarm_on_active=before is not None and event is not None,
                alarm_timely=event is not None and event["time"] - switch <= EARLY,
                pulse_timely=stages["pulse_alarm"], alarm_delay=(event["time"] - switch if event else None),
                repair_bank=repair.get("bank_value"), repair_selected=repair.get("selected_value"),
                repair_tried=bool(repairs), repair_certified=bool(positive),
                translated=any("transport" in cycle["bank"] for cycle in repairs),
                translated_live=any(cycle["selected"] == "transport" and cycle["policy"] == snapshot["policy"] for cycle in positive),
                raw_offered=stages.get("memory_offered", False), raw_live=stages.get("feedback_live") == "raw",
                marker_offered=stages.get("marker_offered", False), marker_live=stages.get("feedback_live") == "markers",
                release=snapshot["policy"] is not None, value=snapshot["value"], predecessor=row["comparator"],
                return_monitor=row["return_control"], calibration_cost=stages["calibration"])


def optional_mean(rows, name):
    values = [row[name] for row in rows if row[name] is not None]
    return mean(values) if values else None


def cell(family, mode, rows, comparator):
    return stage_cell(family, mode, rows, comparator, FAMILIES[family].baseline, CELLS)


def stage_cell(family, mode, rows, comparator, floor, registered_cells):
    width = 1 - floor
    tail = ALPHA / (3 * registered_cells)
    gain_upper = 1 - lower_mean([(1 - row["value"]) / width for row in rows], tail)
    available_upper = upper_binomial(sum(row["release"] for row in rows), len(rows), tail)
    upper = min(gain_upper, available_upper)
    feasible_lower = lower_mean([(value - floor) / width for value in comparator], tail)
    ratio = upper / feasible_lower if feasible_lower > 0 else None
    counts = ("fit_reward", "initial_certificate", "available_before", "alarm_on_active", "alarm_timely", "pulse_timely",
              "repair_tried", "repair_certified", "translated", "translated_live", "release")
    estimates = ("offered_bank", "screened_candidate", "alarm_delay", "repair_bank", "repair_selected",
                 "value", "predecessor", "return_monitor", "calibration_cost")
    return dict(family=family, regime=mode, draws=len(rows), feasible_return=mean(comparator),
                feasible_return_lower=floor + width * feasible_lower, learner_return_upper=floor + width * upper,
                oracle_fraction_upper=ratio, below_80=ratio is not None and ratio < 0.80,
                **{field: sum(row[field] for row in rows) for field in counts},
                **{field: optional_mean(rows, field) for field in estimates})


def report(directory, witness, output, families):
    rows = frozen_records(directory, families)
    comparisons = witness_returns(witness, families)
    cells = [cell(family, mode, rows[family, mode], comparisons[family, mode]) for family in families for mode in regimes(family)]
    output.mkdir(parents=True, exist_ok=True)
    write_csv(output / "transfer-stages.csv", cells)
    print(f"Verified {len(cells)} complete stage and native-feasibility comparisons.")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input", type=Path, required=True)
    parser.add_argument("--witness", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--family", choices=QUALIFIED)
    args = parser.parse_args()
    report(args.input, args.witness, args.output, (args.family,) if args.family else QUALIFIED)
