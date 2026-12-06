"""Verify the sealed archive learner on a new family with eligible action effects."""

import argparse
from pathlib import Path
from statistics import mean

from confirmatory.study import file_hash, read_json, write_csv, write_json
from online_study.__main__ import compressed_records, read_records
from wide_transfer.archive_companion_panel import FAMILY, FAMILIES, IDENTITY, TopSpinEpisodes, distances, moved, regimes
from wide_transfer.archived_evaluation import MATCHED, ArchiveEvaluation, assessment
from wide_transfer.continual_evaluation import TOTAL
from wide_transfer.verify import ROOT
from wide_transfer.verify_archive import verify_archive


DRAW_BASE, DRAWS, SHARDS, SMOKE_DRAW = 975000, 256, 64, 976000
WITNESS_DRAWS = range(977000, 977032)
PANEL = ArchiveEvaluation("archive-top-spin-companion", FAMILIES, TopSpinEpisodes, regimes)
PANEL.qualified, PANEL.controls, PANEL.comparisons = 10, 2, 6


def lock():
    verify_archive()
    manifest = ROOT / "wide_transfer" / "archive-companion-lock.json"
    for file, digest in read_json(manifest)["sources"].items():
        if file_hash(ROOT / file) != digest:
            raise ValueError(f"archive companion source changed: {file}")
    return file_hash(manifest)


def generate(shard, output, smoke):
    digest = lock()
    output.mkdir(parents=True, exist_ok=True)
    path = output / f"{FAMILY}-{shard}.jsonl.gz"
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
            raise ValueError(f"unverified archive companion shard: {path.name}")
        for row in rows:
            mode = row["regime"]
            key = mode, row["draw"]
            if row["family"] != FAMILY or key in seen or key not in expected:
                raise ValueError(f"unregistered or duplicate archive companion draw: {key}")
            learned = row.pop("learner")
            if learned["spent"] != TOTAL or learned["blocked"] or (mode in MATCHED) != (row["comparator"] is not None):
                raise ValueError(f"invalid companion interaction budget or comparator: {key}")
            groups[mode].append(row)
            seen.add(key)
    if seen != expected:
        raise ValueError(f"archive companion incomplete: {len(expected - seen)} missing draws")
    cells = [PANEL.aggregate(FAMILY, mode, sorted(rows, key=lambda row: row["draw"])) for mode, rows in groups.items()]
    verdict = assessment(cells)
    output.mkdir(parents=True, exist_ok=True)
    write_csv(output / "cells.csv", cells)
    write_json(output / "verdict.json", verdict)
    print(verdict)


def feasible(mode, draw):
    world = TopSpinEpisodes(FAMILY, mode, 0, f"archive-top-spin-witness:{draw}")
    world.reset()
    target = world.task.alternate if mode == "objective" else IDENTITY
    remaining = distances(target)
    for _ in range(world.interface.horizon - 1):
        board = world.task.board
        action = min(world.task.actions, key=lambda command: remaining[moved(board, command)])
        if mode == "actions":
            action = (action - 1) % len(world.task.actions)
        _, outcome = world.step(action)
        if outcome.done:
            return outcome.reward, world.spent
    return world.step(world.interface.fallback)[1].reward, world.spent


def witness(output):
    lock()
    rows = [dict(family=FAMILY, regime=mode, draw=draw, value=value, interactions=spent)
            for mode in regimes(FAMILY) for draw in WITNESS_DRAWS for value, spent in (feasible(mode, draw),)]
    summary = []
    for mode in regimes(FAMILY):
        group = [row for row in rows if row["regime"] == mode]
        summary.append(dict(family=FAMILY, regime=mode, draws=len(group),
                            success=sum(row["value"] == 1 for row in group),
                            value=mean(row["value"] for row in group), interactions=mean(row["interactions"] for row in group)))
    output.mkdir(parents=True, exist_ok=True)
    write_csv(output / "draws.csv", rows)
    write_csv(output / "witness.csv", summary)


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
    sub = commands.add_parser("witness")
    sub.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    if args.command == "summarize":
        summarize(args.input, args.output)
    elif args.command == "witness":
        witness(args.output)
    else:
        generate(args.shard, args.output, args.command == "smoke")
