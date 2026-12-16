"""Execute and verify the held-out inventory companion on the sealed learner."""

import argparse
from functools import cache
from pathlib import Path

from confirmatory.study import file_hash, read_json, write_csv, write_json
from online_study.__main__ import compressed_records, read_records
from wide_transfer.archived_evaluation import MATCHED
from wide_transfer.continual_evaluation import TOTAL
from wide_transfer.inventory_oracle import witness
from wide_transfer.inventory_panel import FAMILIES, FAMILY, InventoryEpisodes, regimes
from wide_transfer.replanning_evaluation import ReplanningEvaluation, assessment
from wide_transfer.verify import ROOT
from wide_transfer.verify_replanning import verify_replanning


DRAW_BASE, DRAWS, SHARDS, SMOKE_DRAW = 997000, 256, 32, 998000
MANIFEST = ROOT / "wide_transfer" / "inventory-panel-lock.json"
ORACLE = ROOT / "wide_transfer" / "inventory-oracle.json"


@cache
def oracle_bounds():
    return {mode: entry["oracle_payoff_upper"] for mode, entry in read_json(ORACLE).items()}


def oracle_upper(family, regime, draw):
    return oracle_bounds()[regime]


PANEL = ReplanningEvaluation("external-inventory-companion", FAMILIES, InventoryEpisodes, regimes, oracle_upper)


def lock():
    verify_replanning()
    for path, digest in read_json(MANIFEST)["sources"].items():
        if file_hash(ROOT / path) != digest:
            raise ValueError(f"inventory companion source changed: {path}")
    if oracle_bounds().keys() != set(regimes(FAMILY)):
        raise ValueError("the exact inventory oracle does not cover the complete panel")
    return file_hash(MANIFEST)


def generate(shard, output, smoke=False):
    digest = lock()
    draws = (SMOKE_DRAW,) if smoke else range(DRAW_BASE + shard, DRAW_BASE + DRAWS, SHARDS)
    modes = regimes(FAMILY)
    output.mkdir(parents=True, exist_ok=True)
    target = output / f"inventory-{shard}.jsonl.gz"
    with compressed_records(target) as write:
        for draw in draws:
            for mode in modes:
                write(PANEL.case(FAMILY, mode, draw))
    write_json(target.with_suffix(".json"), dict(sha256=file_hash(target), lock=digest, rows=len(draws) * len(modes)))


def summarize(directory, output):
    digest = lock()
    groups = {mode: [] for mode in regimes(FAMILY)}
    expected = {(mode, draw) for mode in groups for draw in range(DRAW_BASE, DRAW_BASE + DRAWS)}
    seen = set()
    for path in sorted(directory.rglob("*.jsonl.gz")):
        rows = list(read_records(path))
        manifest = dict(sha256=file_hash(path), lock=digest, rows=len(rows))
        if read_json(path.with_suffix(".json")) != manifest:
            raise ValueError(f"inventory shard failed source and record verification: {path.name}")
        for row in rows:
            mode, draw = row["regime"], row["draw"]
            if row["family"] != FAMILY or (mode, draw) in seen or (mode, draw) not in expected:
                raise ValueError(f"unregistered or duplicate inventory decision: {row['family']}/{mode}/{draw}")
            fitted = row.pop("learner")
            if fitted["spent"] != TOTAL or fitted["blocked"]:
                raise ValueError(f"inventory decision violated the shared budget: {mode}/{draw}")
            if (row["comparator"] is not None) != (mode in MATCHED) or (row["inverse_comparator"] is not None) != (mode == "dynamics"):
                raise ValueError(f"invalid matched comparison availability: {mode}/{draw}")
            if row["oracle_upper"] != oracle_upper(FAMILY, mode, draw):
                raise ValueError(f"invalid exact oracle payoff: {mode}/{draw}")
            seen.add((mode, draw))
            groups[mode].append(row)
    if seen != expected:
        raise ValueError(f"inventory panel incomplete: {len(expected - seen)} registered records missing")
    cells = [PANEL.aggregate(FAMILY, mode, sorted(rows, key=lambda row: row["draw"])) for mode, rows in groups.items()]
    verdict = assessment(cells)
    output.mkdir(parents=True, exist_ok=True)
    write_csv(output / "cells.csv", cells)
    write_json(output / "verdict.json", verdict)
    print(verdict)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    runs = parser.add_subparsers(dest="command", required=True)
    for command in ("generate", "smoke"):
        execute = runs.add_parser(command)
        execute.add_argument("--shard", type=int, choices=range(SHARDS), default=0)
        execute.add_argument("--output", type=Path, required=True)
    report = runs.add_parser("summarize")
    report.add_argument("--input", type=Path, required=True)
    report.add_argument("--output", type=Path, required=True)
    native = runs.add_parser("witness")
    native.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    if args.command == "witness":
        lock()
        witness(args.output)
        if args.output.read_bytes() != ORACLE.read_bytes():
            raise ValueError("the new exact calculation differs from the registered oracle")
    elif args.command == "summarize":
        summarize(args.input, args.output)
    else:
        generate(args.shard, args.output, args.command == "smoke")
