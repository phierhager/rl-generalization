"""Run the sealed partial repair learner on the registered external families."""

import argparse
import json
from pathlib import Path

from confirmatory.study import file_hash, read_json, write_csv, write_json
from online_study.__main__ import compressed_records, read_records
from wide_transfer.continual_evaluation import CHANGE_WINDOW, RECOVERY, TOTAL
from wide_transfer.live_response_mechanisms import describe, stage_cell, verified_witness
from wide_transfer.partial_repair_evaluation import (
    ENGINEERING_DRAW, NAMESPACE, QUALIFICATION_DRAWS, WITNESS_DRAWS, PartialRepairEvaluation, assessment,
)
from wide_transfer.partial_repair_panel import FAMILIES, PartialRepairEpisodes, oracle_upper, regimes
from wide_transfer.verify import ROOT
from wide_transfer.verify_partial_repair import verify_partial_repair


SHARDS = {"graph_coloring": 32, "capacitated_routing": 32, "hopper": 64, "coloring_unprotected": 8}
PANEL = PartialRepairEvaluation(NAMESPACE, FAMILIES, PartialRepairEpisodes, regimes, oracle_upper)


def lock():
    verify_partial_repair()
    manifest = ROOT / "wide_transfer" / "partial-repair-panel-lock.json"
    for path, digest in read_json(manifest)["sources"].items():
        if file_hash(ROOT / path) != digest:
            raise ValueError(f"the held-out partial repair source changed: {path}")
    return file_hash(manifest)


def generate(family, shard, output, smoke):
    seal = lock()
    if not 0 <= shard < SHARDS[family]:
        raise ValueError("unregistered partial repair shard")
    draws = (ENGINEERING_DRAW,) if smoke else QUALIFICATION_DRAWS[shard::SHARDS[family]]
    output.mkdir(parents=True, exist_ok=True)
    path = output / f"{family}-{shard}.jsonl.gz"
    with compressed_records(path) as write:
        for draw in draws:
            for mode in regimes(family):
                write(PANEL.case(family, mode, draw))
    metadata = dict(sha256=file_hash(path), lock=seal, rows=len(draws) * len(regimes(family)))
    write_json(path.with_suffix(".json"), metadata)
    print(metadata)


def summarize(directory, witness, output, families):
    seal = lock()
    cases = {(family, mode): [] for family in families for mode in regimes(family)}
    qualified = {key: FAMILIES[key[0]].baseline for key in cases if FAMILIES[key[0]].qualified}
    stages = {key: [] for key in qualified}
    expected = {(family, mode, draw) for family, mode in cases for draw in QUALIFICATION_DRAWS}
    seen = set()
    for path in sorted(directory.rglob("*.jsonl.gz")):
        records = list(read_records(path))
        if read_json(path.with_suffix(".json")) != dict(sha256=file_hash(path), lock=seal, rows=len(records)):
            raise ValueError(f"held-out partial repair shard failed verification: {path.name}")
        for row in records:
            family, mode, draw = identity = row["family"], row["regime"], row["draw"]
            if identity in seen or identity not in expected:
                raise ValueError(f"unregistered or duplicate identity {identity}")
            learner, key = row["learner"], (family, mode)
            upper = oracle_upper(family, mode, draw) if key in qualified else None
            if (learner["blocked"] or learner["spent"] != TOTAL or row["cutoff"] != row["switch"] + RECOVERY
                or not CHANGE_WINDOW[0] <= row["switch"] <= CHANGE_WINDOW[1] or row["oracle_upper"] != upper
                or (key in qualified) != (row["comparator"] is not None)
                or (key in qualified and mode == "actions") != (row["return_control"] is not None)):
                raise ValueError(f"invalid budget, edit, or comparisons on {identity}")
            if key in qualified:
                stages[key].append(describe(row))
            row.pop("learner")
            cases[key].append(row)
            seen.add(identity)
    if seen != expected:
        raise ValueError(f"registered partial repair panel is incomplete, {len(expected - seen)} missing identities")
    cells = [PANEL.aggregate(*key, sorted(rows, key=lambda row: row["draw"])) for key, rows in cases.items()]
    verdict = assessment(cells) if set(families) == set(FAMILIES) else None
    output.mkdir(parents=True, exist_ok=True)
    write_csv(output / "cells.csv", cells)
    write_json(output / "verdict.json", verdict)
    if witness is not None and qualified:
        independent = verified_witness(witness, qualified, WITNESS_DRAWS)
        write_csv(output / "transfer-stages.csv", [stage_cell(*key, stages[key], independent[key], floor, PANEL.qualified)
                                                   for key, floor in qualified.items()])
    print(verdict)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="command", required=True)
    commands.add_parser("matrix")
    for name in ("smoke", "generate"):
        writer = commands.add_parser(name)
        writer.add_argument("--family", choices=FAMILIES, required=True)
        writer.add_argument("--shard", type=int, default=0)
        writer.add_argument("--output", type=Path, required=True)
    report = commands.add_parser("summarize")
    report.add_argument("--family", choices=FAMILIES)
    report.add_argument("--input", type=Path, required=True)
    report.add_argument("--witness", type=Path)
    report.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    if args.command == "matrix":
        lock()
        shards = [dict(family=family, shard=shard) for family, count in SHARDS.items() for shard in range(count)]
        witnesses = [dict(family=family, regime=mode) for family, spec in FAMILIES.items() if spec.qualified for mode in regimes(family)]
        print(json.dumps(dict(primary=dict(include=shards), witness=dict(include=witnesses))))
    elif args.command == "summarize":
        summarize(args.input, args.witness, args.output, (args.family,) if args.family else tuple(FAMILIES))
    else:
        generate(args.family, args.shard, args.output, args.command == "smoke")


if __name__ == "__main__":
    main()
