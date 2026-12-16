"""Summarize qualification and the preregistered paired portfolio replay."""

import argparse
from csv import DictReader
from pathlib import Path

from confirmatory.study import write_csv
from wide_transfer import response_generalization_panel as design
from wide_transfer.certified_feedback_switch_study import DRAWS
from wide_transfer.completion_portfolio_report import summarize, witness
from wide_transfer.monitored_stage_counts import verified_shard
from wide_transfer.public_response_comparison import summarize as compare
from wide_transfer.public_response_evaluation import STAGES


def report(directory, output, family):
    summarize(design, directory, output, family)
    for name in ("conditional-stages.csv", "availability-and-gain.csv", "checkpoint-changes.csv"):
        path = output / name
        if path.is_file():
            with path.open(newline="") as source:
                rows = [dict(row, panel="public_response") for row in DictReader(source)]
            write_csv(path, rows)

    seal = design.lock()
    with (output / "cells.csv").open(newline="") as source:
        cells = [row for row in DictReader(source) if row["qualified"] == "True"]
    if not cells:
        return
    fields = ("family", "regime", "draws", *STAGES)
    write_csv(output / "public-response-stages.csv", [{field: row[field] for field in fields} for row in cells])
    groups = {(cell["family"], cell["regime"]): [] for cell in cells}
    names = {env for env, _ in groups}
    for path in sorted(directory.rglob("*.jsonl.gz")):
        env = path.stem.removesuffix(".jsonl").rsplit("-", 1)[0]
        if env not in names:
            continue
        _, records = verified_shard(path, seal)
        for row in records:
            if row.get("previous_response_comparison") is not None:
                keys = ("family", "regime", "draw", "clock", "checkpoints", "previous_response_comparison")
                pared = {key: row[key] for key in keys}
                pared["learner"] = {"paid": row["learner"]["paid"]}
                groups[row["family"], row["regime"]].append(pared)
    write_csv(output / "paired-preceding-learner.csv", [compare(rows, DRAWS, design.PANEL.qualified) for rows in groups.values()])


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="command", required=True)
    native = commands.add_parser("witness")
    native.add_argument("--family", required=True, choices=design.FAMILIES)
    native.add_argument("--regime", required=True)
    native.add_argument("--output", type=Path, required=True)
    complete = commands.add_parser("summarize")
    complete.add_argument("--family", choices=design.FAMILIES)
    complete.add_argument("--input", type=Path, dest="directory", required=True)
    complete.add_argument("--output", type=Path, required=True)
    settings = vars(parser.parse_args())
    if settings.pop("command") == "witness":
        witness(design, **settings)
    else:
        report(**settings)
