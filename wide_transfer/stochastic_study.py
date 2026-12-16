"""Run and verify the preregistered stochastic-response panel."""

import argparse
from pathlib import Path

from confirmatory.study import file_hash, read_json, write_csv, write_json
from online_study.__main__ import compressed_records, read_records
from wide_transfer.continual_evaluation import TOTAL
from wide_transfer.stochastic_evaluation import MATCHED, StochasticEvaluation, assessment
from wide_transfer.stochastic_panel import FAMILIES, StochasticEpisodes, regimes
from wide_transfer.verify import ROOT
from wide_transfer.verify_stochastic import verify_stochastic


DRAW_BASE, DRAWS, SHARDS, SMOKE_DRAW = 960000, 256, 32, 961000
PANEL = StochasticEvaluation("stochastic-response-panel", FAMILIES, StochasticEpisodes, regimes)


def lock():
    verify_stochastic()
    path = ROOT / "wide_transfer" / "stochastic-panel-lock.json"
    for name, digest in read_json(path)["sources"].items():
        if file_hash(ROOT / name) != digest:
            raise ValueError(f"stochastic panel source changed: {name}")
    return file_hash(path)


def generate(family, shard, output, smoke):
    digest = lock()
    output.mkdir(parents=True, exist_ok=True)
    path = output / f"{family}-{shard}.jsonl.gz"
    draws = (SMOKE_DRAW,) if smoke else range(DRAW_BASE + shard, DRAW_BASE + DRAWS, SHARDS)
    with compressed_records(path) as write:
        for draw in draws:
            for mode in regimes(family):
                write(PANEL.case(family, mode, draw))
    write_json(path.with_suffix(".json"), dict(sha256=file_hash(path), lock=digest, rows=len(draws) * len(regimes(family))))


def summarize(directory, output):
    digest = lock()
    groups = {(family, regime): [] for family in FAMILIES for regime in regimes(family)}
    expected = {(family, regime, draw) for family, regime in groups for draw in range(DRAW_BASE, DRAW_BASE + DRAWS)}
    seen = set()
    for path in sorted(directory.rglob("*.jsonl.gz")):
        rows = list(read_records(path))
        if read_json(path.with_suffix(".json")) != dict(sha256=file_hash(path), lock=digest, rows=len(rows)):
            raise ValueError(f"sealed shard mismatch: {path.name}")
        for row in rows:
            identity = row["family"], row["regime"], row["draw"]
            if identity in seen or identity not in expected:
                raise ValueError(f"duplicate or unregistered draw: {identity}")
            trained = row.pop("learner")
            matched = FAMILIES[row["family"]].qualified and row["regime"] in MATCHED
            if trained["spent"] != TOTAL or trained["blocked"] or matched != (row["comparator"] is not None):
                raise ValueError(f"invalid interaction budget or comparator: {identity}")
            seen.add(identity)
            groups[identity[:2]].append(row)
    if seen != expected:
        raise ValueError(f"stochastic panel incomplete: {len(expected - seen)} missing draws")
    cells = [PANEL.aggregate(*identity, sorted(rows, key=lambda row: row["draw"])) for identity, rows in groups.items()]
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
    sub = commands.add_parser("summarize")
    sub.add_argument("--input", type=Path, required=True)
    sub.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    if args.command == "summarize":
        summarize(args.input, args.output)
    else:
        generate(args.family, args.shard, args.output, args.command == "smoke")
