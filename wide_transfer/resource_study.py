"""Verify transfer of the two sealed learners on irreversible native schedules."""

import argparse
from pathlib import Path

from confirmatory.study import file_hash, read_json, write_csv, write_json
from online_study.__main__ import compressed_records, read_records
from wide_transfer.archived_evaluation import MATCHED, ArchiveEvaluation, assessment
from wide_transfer.continual_evaluation import TOTAL
from wide_transfer.resource_panel import FAMILIES, ResourceEpisodes, regimes
from wide_transfer.resource_witness import witness
from wide_transfer.verify import ROOT
from wide_transfer.verify_archive import verify_archive


DRAW_BASE, DRAWS, SHARDS, SMOKE_DRAW = 985000, 256, 32, 986000
PANEL = ArchiveEvaluation("resource-allocation-transfer", FAMILIES, ResourceEpisodes, regimes)
PANEL.qualified, PANEL.controls, PANEL.comparisons = 10, 2, 6


def lock():
    verify_archive()
    manifest = ROOT / "wide_transfer" / "resource-panel-lock.json"
    for path, digest in read_json(manifest)["sources"].items():
        if file_hash(ROOT / path) != digest:
            raise ValueError(f"resource panel source changed: {path}")
    return file_hash(manifest)


def generate(family, shard, output, smoke):
    digest = lock()
    output.mkdir(parents=True, exist_ok=True)
    data = output / f"{family}-{shard}.jsonl.gz"
    draws = (SMOKE_DRAW,) if smoke else range(DRAW_BASE + shard, DRAW_BASE + DRAWS, SHARDS)
    with compressed_records(data) as write:
        for draw in draws:
            for mode in regimes(family):
                write(PANEL.case(family, mode, draw))
    write_json(data.with_suffix(".json"), dict(sha256=file_hash(data), lock=digest,
                                               rows=len(draws) * len(regimes(family))))


def summarize(source, output):
    digest = lock()
    cells = {(family, mode): [] for family in FAMILIES for mode in regimes(family)}
    expected = {(family, mode, draw) for family, mode in cells for draw in range(DRAW_BASE, DRAW_BASE + DRAWS)}
    seen = set()
    for path in sorted(source.rglob("*.jsonl.gz")):
        rows = list(read_records(path))
        metadata = dict(sha256=file_hash(path), lock=digest, rows=len(rows))
        if read_json(path.with_suffix(".json")) != metadata:
            raise ValueError(f"resource panel shard failed verification: {path.name}")
        for row in rows:
            family, mode = row["family"], row["regime"]
            identity = family, mode, row["draw"]
            if identity not in expected or identity in seen:
                raise ValueError(f"unregistered or duplicate draw: {identity}")
            learner = row.pop("learner")
            matched = FAMILIES[family].qualified and mode in MATCHED
            if learner["spent"] != TOTAL or learner["blocked"] or matched != (row["comparator"] is not None):
                raise ValueError(f"invalid resource panel budget or comparison: {identity}")
            seen.add(identity)
            cells[family, mode].append(row)
    if seen != expected:
        raise ValueError(f"resource panel incomplete: {len(expected - seen)} missing draws")
    results = [PANEL.aggregate(*key, sorted(rows, key=lambda row: row["draw"])) for key, rows in cells.items()]
    verdict = assessment(results)
    output.mkdir(parents=True, exist_ok=True)
    write_csv(output / "cells.csv", results)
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
    comparison = commands.add_parser("witness")
    comparison.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    if args.command == "witness":
        lock()
        witness(args.output)
    elif args.command == "summarize":
        summarize(args.input, args.output)
    else:
        generate(args.family, args.shard, args.output, args.command == "smoke")
