"""Verify a genuinely new continuous cohort for the frozen ninth learner."""

import argparse
from pathlib import Path

from confirmatory.study import file_hash, read_json, write_csv, write_json
from online_study.__main__ import compressed_records, read_records
from wide_transfer.continual_evaluation import TOTAL
from wide_transfer.spatial_evaluation import MATCHED, SpatialEvaluation, assessment
from wide_transfer.stochastic_panel import FAMILIES, StochasticEpisodes, regimes
from wide_transfer.verify import ROOT
from wide_transfer.verify_spatial import verify_spatial


FAMILY = "swimmer"
DRAW_BASE, DRAWS, SHARDS, SMOKE_DRAW = 955000, 256, 64, 956000
PANEL = SpatialEvaluation("ninth-learner-companion", {FAMILY: FAMILIES[FAMILY]}, StochasticEpisodes, regimes)
PANEL.qualified, PANEL.controls, PANEL.comparisons = 10, 2, 6


def lock():
    verify_spatial()
    path = ROOT / "wide_transfer" / "spatial-companion-lock.json"
    for source, digest in read_json(path)["sources"].items():
        if file_hash(ROOT / source) != digest:
            raise ValueError(f"companion source changed: {source}")
    return file_hash(path)


def generate(shard, output, smoke):
    digest = lock()
    output.mkdir(parents=True, exist_ok=True)
    path = output / f"swimmer-{shard}.jsonl.gz"
    draws = (SMOKE_DRAW,) if smoke else range(DRAW_BASE + shard, DRAW_BASE + DRAWS, SHARDS)
    with compressed_records(path) as write:
        for draw in draws:
            for mode in regimes(FAMILY):
                write(PANEL.case(FAMILY, mode, draw))
    write_json(path.with_suffix(".json"), dict(sha256=file_hash(path), lock=digest, rows=len(draws) * len(regimes(FAMILY))))


def summarize(source, output):
    digest = lock()
    groups = {mode: [] for mode in regimes(FAMILY)}
    expected = {(mode, draw) for mode in groups for draw in range(DRAW_BASE, DRAW_BASE + DRAWS)}
    seen = set()
    for path in sorted(source.rglob("*.jsonl.gz")):
        rows = list(read_records(path))
        if read_json(path.with_suffix(".json")) != dict(sha256=file_hash(path), lock=digest, rows=len(rows)):
            raise ValueError(f"unverified companion shard: {path.name}")
        for row in rows:
            mode = row["regime"]
            key = mode, row["draw"]
            if row["family"] != FAMILY or key in seen or key not in expected:
                raise ValueError(f"unregistered or duplicate companion draw: {key}")
            learned = row.pop("learner")
            if learned["spent"] != TOTAL or learned["blocked"] or (mode in MATCHED) != (row["comparator"] is not None):
                raise ValueError(f"invalid interaction budget or comparator: {key}")
            groups[mode].append(row)
            seen.add(key)
    if seen != expected:
        raise ValueError(f"companion draw set incomplete: {len(expected - seen)} missing draws")
    cells = [PANEL.aggregate(FAMILY, mode, sorted(rows, key=lambda row: row["draw"])) for mode, rows in groups.items()]
    decision = assessment(cells)
    output.mkdir(parents=True, exist_ok=True)
    write_csv(output / "cells.csv", cells)
    write_json(output / "verdict.json", decision)
    print(decision)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="command", required=True)
    for name in ("smoke", "generate"):
        sub = commands.add_parser(name)
        sub.add_argument("--shard", type=int, choices=range(SHARDS), default=0)
        sub.add_argument("--output", type=Path, required=True)
    sub = commands.add_parser("summarize")
    sub.add_argument("--input", type=Path, required=True)
    sub.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    if args.command == "summarize":
        summarize(args.input, args.output)
    else:
        generate(args.shard, args.output, args.command == "smoke")
