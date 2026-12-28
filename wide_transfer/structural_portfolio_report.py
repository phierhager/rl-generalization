"""Write independently scored feasibility outcomes and registered qualification reports."""

import argparse
from csv import DictReader
from pathlib import Path
from statistics import mean

from confirmatory.study import write_csv
from wide_transfer.certified_feedback_switch_study import WITNESS_DRAWS, report
from wide_transfer.structural_portfolio_evaluation import STAGES
from wide_transfer import structural_portfolio_panel as design


def witness(family, regime, output):
    seal = design.lock()
    floor = design.FAMILIES[family].baseline
    rows = []
    for draw in WITNESS_DRAWS:
        value, = design.feasible_values(family, regime, f"structural-native-witness:{family}:{draw}", 1)
        rows.append(dict(family=family, regime=regime, draw=draw, value=value, success=value > floor, lock=seal))
    output.mkdir(parents=True, exist_ok=True)
    write_csv(output / "draws.csv", rows)
    write_csv(output / "witness.csv", [dict(family=family, regime=regime, draws=len(rows), value=mean(r["value"] for r in rows),
                                           success=sum(r["success"] for r in rows), lock=seal)])


def summarize(directory, output, family=None):
    report(design, directory, output, family)
    for name in ("conditional-stages.csv", "availability-and-gain.csv", "checkpoint-changes.csv"):
        path = output / name
        if path.is_file():
            with path.open(newline="") as source:
                rows = [dict(row, panel="structural_portfolio") for row in DictReader(source)]
            write_csv(path, rows)
    with (output / "cells.csv").open(newline="") as source:
        qualified = [row for row in DictReader(source) if row["qualified"] == "True"]
    if qualified:
        write_csv(output / "structural-stages.csv", [
            {key: row[key] for key in ("family", "regime", "draws", *STAGES)} for row in qualified
        ])


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="command", required=True)
    feasibility = commands.add_parser("witness")
    feasibility.add_argument("--family", required=True, choices=design.WITNESSES)
    feasibility.add_argument("--regime", required=True)
    feasibility.add_argument("--output", required=True, type=Path)
    qualification = commands.add_parser("summarize")
    qualification.add_argument("--input", required=True, type=Path, dest="directory")
    qualification.add_argument("--output", required=True, type=Path)
    qualification.add_argument("--family", choices=design.FAMILIES)
    options = vars(parser.parse_args())
    if options.pop("command") == "witness":
        if options["regime"] not in design.regimes(options["family"]):
            parser.error("the witness regime must be registered for the family")
        witness(**options)
    else:
        summarize(**options)
