"""Report independent attainment and completion transfer stages."""

import argparse
from csv import DictReader
from importlib import import_module
from pathlib import Path
from statistics import mean

from confirmatory.study import write_csv
from wide_transfer.certified_feedback_switch_study import WITNESS_DRAWS, report
from wide_transfer.completion_portfolio_evaluation import STAGES
from wide_transfer.motion_portfolio_evaluation import STAGES as MOTION_STAGES
from wide_transfer.structural_portfolio_evaluation import STAGES as STRUCTURAL_STAGES
from wide_transfer.temporal_portfolio_evaluation import STAGES as TEMPORAL_STAGES


def witness(design, family, regime, output):
    seal = design.lock()
    if not design.FAMILIES[family].qualified or regime not in design.regimes(family):
        raise ValueError("the witness requires a registered native family and law")
    floor = design.FAMILIES[family].baseline
    rows = []
    for draw in WITNESS_DRAWS:
        result, = design.feasible_values(family, regime, f"completion-native-witness:{family}:{draw}", 1)
        if not floor <= result <= 1:
            raise ValueError("the witness left the protected payout range")
        rows.append(dict(family=family, regime=regime, draw=draw, value=result, success=result > floor, lock=seal))
    output.mkdir(parents=True, exist_ok=True)
    write_csv(output / "draws.csv", rows)
    write_csv(output / "witness.csv", [dict(family=family, regime=regime, draws=len(rows), value=mean(r["value"] for r in rows),
                                           success=sum(r["success"] for r in rows), lock=seal)])


def summarize(design, directory, output, family=None):
    report(design, directory, output, family)
    for name in ("conditional-stages.csv", "availability-and-gain.csv", "checkpoint-changes.csv"):
        path = output / name
        if path.is_file():
            with path.open(newline="") as source:
                rows = [dict(row, panel="completion_portfolio") for row in DictReader(source)]
            write_csv(path, rows)
    with (output / "cells.csv").open(newline="") as source:
        rows = [row for row in DictReader(source) if row["qualified"] == "True"]
    fields = ("family", "regime", "draws", *STRUCTURAL_STAGES, *TEMPORAL_STAGES, *MOTION_STAGES, *STAGES)
    if rows:
        write_csv(output / "completion-stages.csv", [{field: row[field] for field in fields} for row in rows])


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--registration", required=True)
    subcommands = parser.add_subparsers(dest="command", required=True)
    feasibility = subcommands.add_parser("witness")
    feasibility.add_argument("--family", required=True)
    feasibility.add_argument("--regime", required=True)
    feasibility.add_argument("--output", required=True, type=Path)
    qualification = subcommands.add_parser("summarize")
    qualification.add_argument("--input", required=True, type=Path, dest="directory")
    qualification.add_argument("--output", required=True, type=Path)
    qualification.add_argument("--family")
    options = vars(parser.parse_args())
    design = import_module(options.pop("registration"))
    if options.pop("command") == "witness":
        witness(design, **options)
    else:
        summarize(design, **options)
