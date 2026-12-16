"""Run and verify the sealed replanning study on its registered native families."""

import argparse
from pathlib import Path

from confirmatory.study import file_hash, read_json, write_csv, write_json
from online_study.__main__ import compressed_records, read_records
from wide_transfer.archived_evaluation import MATCHED
from wide_transfer.continual_evaluation import TOTAL
from wide_transfer.replanning_evaluation import ReplanningEvaluation, assessment
from wide_transfer.replanning_panel import FAMILIES, ReplanningEpisodes, regimes
from wide_transfer.replanning_witness import witness
from wide_transfer.verify import ROOT
from wide_transfer.verify_replanning import verify_replanning


DRAW_BASE, DRAWS, SHARDS, SMOKE_DRAW = 992000, 256, 64, 993000
PANEL = ReplanningEvaluation("external-replanning-panel", FAMILIES, ReplanningEpisodes, regimes)


def lock():
    verify_replanning()
    manifest = ROOT / "wide_transfer" / "replanning-panel-lock.json"
    for path, digest in read_json(manifest)["sources"].items():
        if file_hash(ROOT / path) != digest:
            raise ValueError(f"replanning panel source changed: {path}")
    return file_hash(manifest)


def generate(family, shard, output, smoke):
    digest = lock()
    output.mkdir(parents=True, exist_ok=True)
    path = output / f"{family}-{shard}.jsonl.gz"
    draws = (SMOKE_DRAW,) if smoke else range(DRAW_BASE + shard, DRAW_BASE + DRAWS, SHARDS)
    modes = regimes(family)
    with compressed_records(path) as write:
        for draw in draws:
            for mode in modes:
                write(PANEL.case(family, mode, draw))
    write_json(path.with_suffix(".json"), dict(sha256=file_hash(path), lock=digest, rows=len(draws) * len(modes)))


def summarize(directory, output):
    digest = lock()
    groups = {(family, mode): [] for family in FAMILIES for mode in regimes(family)}
    expected = {(family, mode, draw) for family, mode in groups for draw in range(DRAW_BASE, DRAW_BASE + DRAWS)}
    seen = set()
    for path in sorted(directory.rglob("*.jsonl.gz")):
        rows = list(read_records(path))
        if read_json(path.with_suffix(".json")) != dict(sha256=file_hash(path), lock=digest, rows=len(rows)):
            raise ValueError(f"registered replanning shard failed verification: {path.name}")
        for row in rows:
            family, mode = row["family"], row["regime"]
            identity = family, mode, row["draw"]
            if identity in seen or identity not in expected:
                raise ValueError(f"unregistered or duplicate replanning draw: {identity}")
            learner = row.pop("learner")
            qualified = FAMILIES[family].qualified
            matched = qualified and mode in MATCHED
            extra = qualified and mode == "dynamics"
            if learner["spent"] != TOTAL or learner["blocked"] or matched != (row["comparator"] is not None):
                raise ValueError(f"invalid interaction budget or archived comparison: {identity}")
            if extra != (row["inverse_comparator"] is not None) or row["oracle_upper"] != (1.0 if qualified else None):
                raise ValueError(f"invalid inverse comparison or oracle bound: {identity}")
            seen.add(identity)
            groups[family, mode].append(row)
    if seen != expected:
        raise ValueError(f"replanning panel incomplete: {len(expected - seen)} missing draws")
    cells = [PANEL.aggregate(*key, sorted(rows, key=lambda row: row["draw"])) for key, rows in groups.items()]
    verdict = assessment(cells)
    output.mkdir(parents=True, exist_ok=True)
    write_csv(output / "cells.csv", cells)
    write_json(output / "verdict.json", verdict)
    print(verdict)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="command", required=True)
    for name in ("smoke", "generate"):
        sub = commands.add_parser(name)
        sub.add_argument("--family", choices=FAMILIES, required=True)
        sub.add_argument("--shard", type=int, choices=range(SHARDS), default=0)
        sub.add_argument("--output", type=Path, required=True)
    report = commands.add_parser("summarize")
    report.add_argument("--input", type=Path, required=True)
    report.add_argument("--output", type=Path, required=True)
    native = commands.add_parser("witness")
    native.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    if args.command == "witness":
        lock()
        witness(args.output)
    elif args.command == "summarize":
        summarize(args.input, args.output)
    else:
        generate(args.family, args.shard, args.output, args.command == "smoke")
