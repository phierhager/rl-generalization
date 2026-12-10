"""Partition matched supplied-bank gain losses by release and selection stage."""

import argparse
import csv
from collections import defaultdict
from itertools import product
from math import isclose
from pathlib import Path
from statistics import mean


FLOOR = .25
KNOWN = "witness_known_law"
BLIND = "witness_blind_screen"
CLOCKS = ("clock", "final")
STAGES = ("never_certified", "waiting", "withdrawn", "live")
DRAWS = range(1074100, 1074292)


def describe(rows, clock):
    gains = [float(row["feasible"]) - FLOOR for row in rows]
    values = [float(row[clock + "_return"]) - FLOOR for row in rows]
    groups = {name: [] for name in STAGES}
    for row, gain, value in zip(rows, gains, values, strict=True):
        if row[clock + "_live"] == "True":
            state = "live"
        elif row["certified"] != "True":
            state = "never_certified"
        elif row[clock + "_pending"] == "True":
            state = "waiting"
        else:
            state = "withdrawn"
        groups[state].append(gain - value)
    lost = sum(map(sum, groups.values()))
    if not isclose(lost, sum(gains) - sum(values), abs_tol=1e-9):
        raise ValueError("inconsistent candidate and release accounting")
    persistent = (sum(gain for row, gain in zip(rows, gains, strict=True)
                      if row["certified"] == "True" and row[clock + "_pending"] == "False") / len(rows)
                  if rows[0]["arm"] == KNOWN else None)
    return dict(known_witness_gain=mean(gains), released_gain=mean(values),
                persistent_known_law_gain=persistent,
                oracle_witness_point_fraction=sum(values) / sum(gains) if sum(gains) > 0 else 0.,
                **{f"{state}_draws": len(items) for state, items in groups.items()},
                **{f"{state}_gain_lost": sum(items) / len(rows) for state, items in groups.items()},
                selection_matches=sum(row["name"] == row["regime"] for row in rows),
                alarm_draws=sum(int(row["alarms"]) > 0 for row in rows))


def compare(known, blind, clock):
    classes = defaultdict(list)
    same_choice_live_payoffs = 0
    for first, second in zip(known, blind, strict=True):
        if first["draw"] != second["draw"] or first["feasible"] != second["feasible"]:
            raise ValueError("unmatched evaluation reset")
        a = first[clock + "_live"] == "True"
        b = second[clock + "_live"] == "True"
        known_value = float(first[clock + "_return"])
        blind_value = float(second[clock + "_return"])
        same_choice_live = a and b and second["name"] == second["regime"]
        if same_choice_live and known_value != blind_value:
            raise ValueError("matched live policies had different payoff assessments")
        same_choice_live_payoffs += same_choice_live
        classes[a, b].append(known_value - blind_value)
    return dict(**{f"known_{int(a)}_blind_{int(b)}": len(classes[a, b]) for a, b in product((False, True), repeat=2)},
                **{f"known_minus_blind_{int(a)}{int(b)}": sum(classes[a, b]) / len(known)
                   for a, b in product((False, True), repeat=2)},
                same_choice_live_both=same_choice_live_payoffs,
                additional_blind_audit_end=mean(int(b["audit_end"]) - int(a["audit_end"]) for a, b in zip(known, blind, strict=True)))


def write(output, rows):
    with output.open("w", newline="") as file:
        writer = csv.DictWriter(file, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def report(source, output):
    cases = defaultdict(dict)
    if len(list(source.glob("*.csv"))) != 48:
        raise ValueError("the complete set of 48 original tables is required")
    for path in sorted(source.glob("*.csv")):
        with path.open(newline="") as file:
            for row in csv.DictReader(file):
                key = (row["family"], row["regime"], row["arm"])
                draw = int(row["draw"])
                if draw in cases[key]:
                    raise ValueError("duplicate registered outcome")
                cases[key][draw] = row
    if len(cases) != 30 or any(set(draws) != set(DRAWS) for draws in cases.values()):
        raise ValueError("incomplete experiment roster")
    strata, pairing = [], []
    for family, mode in sorted({(family, mode) for family, mode, _ in cases}):
        arms = {arm: [cases[family, mode, arm][draw] for draw in DRAWS] for arm in (KNOWN, BLIND)}
        for clock in CLOCKS:
            descriptor = dict(family=family, regime=mode, checkpoint=clock, draws=len(DRAWS))
            for arm in (KNOWN, BLIND):
                strata.append(dict(**descriptor, arm=arm, **describe(arms[arm], clock)))
            pairing.append(dict(**descriptor, **compare(arms[KNOWN], arms[BLIND], clock)))
    output.mkdir(parents=True, exist_ok=True)
    write(output / "witness-bank-control-loss-attribution.csv", strata)
    write(output / "witness-bank-control-paired-availability.csv", pairing)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    report(**vars(parser.parse_args()))
