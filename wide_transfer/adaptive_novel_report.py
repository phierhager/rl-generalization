"""Report the protected improvement and structural transfer stages."""

import argparse
from csv import DictReader
from pathlib import Path

from confirmatory.study import write_csv
from wide_transfer import adaptive_novel_panel as design
from wide_transfer.adaptive_structure_evaluation import STAGES
from wide_transfer.completion_portfolio_report import summarize, witness


def report(directory, output, family):
    summarize(design, directory, output, family)
    for name in ("conditional-stages.csv", "availability-and-gain.csv", "checkpoint-changes.csv"):
        path = output / name
        if path.is_file():
            with path.open(newline="") as source:
                rows = [dict(row, panel="adaptive_structure") for row in DictReader(source)]
            write_csv(path, rows)
    with (output / "cells.csv").open(newline="") as source:
        rows = [row for row in DictReader(source) if row["qualified"] == "True"]
    if rows:
        fields = ("family", "regime", "draws", *STAGES)
        write_csv(output / "adaptive-structure-stages.csv", [{field: row[field] for field in fields} for row in rows])


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="command", required=True)
    native = commands.add_parser("witness")
    native.add_argument("--family", required=True)
    native.add_argument("--regime", required=True)
    native.add_argument("--output", type=Path, required=True)
    complete = commands.add_parser("summarize")
    complete.add_argument("--family")
    complete.add_argument("--input", type=Path, dest="directory", required=True)
    complete.add_argument("--output", type=Path, required=True)
    settings = vars(parser.parse_args())
    if settings.pop("command") == "witness":
        witness(design, **settings)
    else:
        report(**settings)
