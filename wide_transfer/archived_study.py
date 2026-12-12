"""Run and verify the registered checked-evidence archive evaluation."""

import argparse
from pathlib import Path

from confirmatory.study import file_hash, read_json, write_csv, write_json
from online_study.__main__ import compressed_records, read_records
from wide_transfer.archived_evaluation import MATCHED, ArchiveEvaluation, assessment
from wide_transfer.archived_panel import FAMILIES, ArchiveEpisodes, regimes
from wide_transfer.continual_evaluation import TOTAL
from wide_transfer.verify import ROOT
from wide_transfer.verify_archive import verify_archive


DRAW_BASE, DRAWS, SHARDS, SMOKE_DRAW = 970000, 256, 64, 971000
PANEL = ArchiveEvaluation("checked-effects-archive-panel", FAMILIES, ArchiveEpisodes, regimes)


def lock():
    verify_archive()
    manifest = ROOT / "wide_transfer" / "archive-panel-lock.json"
    for path, digest in read_json(manifest)["sources"].items():
        if file_hash(ROOT / path) != digest:
            raise ValueError(f"archive panel source changed: {path}")
    return file_hash(manifest)


def generate(family, shard, output, smoke):
    digest = lock()
    output.mkdir(parents=True, exist_ok=True)
    path = output / f"{family}-{shard}.jsonl.gz"
    draws = (SMOKE_DRAW,) if smoke else range(DRAW_BASE + shard, DRAW_BASE + DRAWS, SHARDS)
    with compressed_records(path) as write:
        for draw in draws:
            for regime in regimes(family):
                write(PANEL.case(family, regime, draw))
    write_json(path.with_suffix(".json"), dict(sha256=file_hash(path), lock=digest, rows=len(draws) * len(regimes(family))))


def summarize(directory, output):
    digest = lock()
    cells = {(family, regime): [] for family in FAMILIES for regime in regimes(family)}
    expected = {(family, regime, draw) for family, regime in cells for draw in range(DRAW_BASE, DRAW_BASE + DRAWS)}
    seen = set()
    for path in sorted(directory.rglob("*.jsonl.gz")):
        rows = list(read_records(path))
        if read_json(path.with_suffix(".json")) != dict(sha256=file_hash(path), lock=digest, rows=len(rows)):
            raise ValueError(f"sealed shard mismatch: {path.name}")
        for row in rows:
            family, regime = row["family"], row["regime"]
            identity = family, regime, row["draw"]
            if identity in seen or identity not in expected:
                raise ValueError(f"duplicate or unregistered draw: {identity}")
            learned = row.pop("learner")
            matched = FAMILIES[family].qualified and regime in MATCHED
            if learned["spent"] != TOTAL or learned["blocked"] or matched != (row["comparator"] is not None):
                raise ValueError(f"invalid interaction budget or comparator: {identity}")
            seen.add(identity)
            cells[family, regime].append(row)
    if seen != expected:
        raise ValueError(f"archive panel incomplete: {len(expected - seen)} missing draws")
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
    sub = commands.add_parser("summarize")
    sub.add_argument("--input", type=Path, required=True)
    sub.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    if args.command == "summarize":
        summarize(args.input, args.output)
    else:
        generate(args.family, args.shard, args.output, args.command == "smoke")
