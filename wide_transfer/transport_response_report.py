"""Report external qualification and the matched preceding learner."""

import argparse
from csv import DictReader
from importlib import import_module
from pathlib import Path

from confirmatory.study import read_json, write_csv, write_json
from wide_transfer.certified_feedback_switch_study import DRAWS
from wide_transfer.completion_portfolio_report import summarize, witness
from wide_transfer.monitored_stage_counts import verified_shard
from wide_transfer.public_response_comparison import include, summarize as compare
from wide_transfer.public_response_evaluation import STAGES as RESPONSE_STAGES
from wide_transfer.transport_response_evaluation import STAGES


def paired_rows(design, directory, families):
    seal = design.lock()
    for path in sorted(directory.rglob("*.jsonl.gz")):
        family = path.stem.removesuffix(".jsonl").rsplit("-", 1)[0]
        if family not in families:
            continue
        _, records = verified_shard(path, seal)
        for row in records:
            recorded = row.get("previous_response_comparison") is not None
            if recorded != include(row["draw"]) or row["family"] != family:
                raise ValueError("the paired replay differs from the registered draw subset")
            if recorded:
                fields = ("family", "regime", "draw", "clock", "checkpoints", "previous_response_comparison")
                projected = {field: row[field] for field in fields}
                projected["learner"] = {"paid": row["learner"]["paid"]}
                yield projected


def report(design, directory, output, family):
    summarize(design, directory, output, family)
    for name in ("conditional-stages.csv", "availability-and-gain.csv", "checkpoint-changes.csv"):
        path = output / name
        if path.is_file():
            with path.open(newline="") as source:
                rows = [dict(row, panel="transport_response") for row in DictReader(source)]
            write_csv(path, rows)

    with (output / "cells.csv").open(newline="") as source:
        cells = [row for row in DictReader(source) if row["qualified"] == "True"]
    if not cells:
        return
    fields = ("family", "regime", "draws", *RESPONSE_STAGES, *STAGES)
    write_csv(output / "transport-response-stages.csv", [{field: row[field] for field in fields} for row in cells])

    cohorts = {(row["family"], row["regime"]): [] for row in cells}
    for row in paired_rows(design, directory, {env for env, _ in cohorts}):
        cohorts[row["family"], row["regime"]].append(row)
    effects = [compare(rows, DRAWS, design.PANEL.qualified) for rows in cohorts.values()]
    write_csv(output / "paired-preceding-learner.csv", effects)
    improved = [dict(family=row["family"], regime=row["regime"]) for row in effects
                if row["regime"] != "stationary" and row["sampled_lower"] > 0 and row["final_lower"] > 0]
    families = sorted({row["family"] for row in improved})
    verdict = output / "verdict.json"
    write_json(verdict, dict(read_json(verdict), recovery_lift_cells=improved, recovery_lift_families=families,
                             recovery_lift_pass=(len(families) >= 2) if family is None else None))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--registration", required=True)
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
    registration = import_module(settings.pop("registration"))
    if settings.pop("command") == "witness":
        witness(registration, **settings)
    else:
        report(registration, **settings)
