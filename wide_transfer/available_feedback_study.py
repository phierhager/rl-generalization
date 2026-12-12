"""Evaluate the sealed availability learner on independently registered families."""

import argparse
import json
from pathlib import Path

from confirmatory.study import file_hash, read_json, write_csv, write_json
from online_study.__main__ import compressed_records, read_records
from wide_transfer.available_feedback_evaluation import (
    ENGINEERING_DRAW, NAMESPACE, QUALIFICATION_DRAWS, WITNESS_DRAWS, AvailableFeedbackEvaluation, assessment,
)
from wide_transfer.available_feedback_panel import AvailableEpisodes, FAMILIES, oracle_upper, regimes
from wide_transfer.continual_evaluation import CHANGE_WINDOW, RECOVERY, TOTAL
from wide_transfer.live_response_mechanisms import describe, stage_cell, verified_witness
from wide_transfer.verify import ROOT
from wide_transfer.verify_available_feedback import verify_available_feedback


SHARDS = {"connector": 32, "bipedal_walker": 64, "level_foraging": 32, "walker_unprotected": 8}
PANEL = AvailableFeedbackEvaluation(NAMESPACE, FAMILIES, AvailableEpisodes, regimes, oracle_upper)


def lock():
    verify_available_feedback()
    manifest = ROOT / "wide_transfer" / "available-feedback-panel-lock.json"
    for path, digest in read_json(manifest)["sources"].items():
        if file_hash(ROOT / path) != digest:
            raise ValueError(f"the registered availability panel source changed: {path}")
    return file_hash(manifest)


def generate(family, shard, output, smoke):
    digest = lock()
    draws = (ENGINEERING_DRAW,) if smoke else QUALIFICATION_DRAWS[shard::SHARDS[family]]
    if not 0 <= shard < SHARDS[family]:
        raise ValueError("unregistered availability shard")
    modes = regimes(family)
    output.mkdir(parents=True, exist_ok=True)
    path = output / f"{family}-{shard}.jsonl.gz"
    with compressed_records(path) as write:
        for draw in draws:
            for mode in modes:
                write(PANEL.case(family, mode, draw))
    metadata = dict(sha256=file_hash(path), lock=digest, rows=len(draws) * len(modes))
    write_json(path.with_suffix(".json"), metadata)
    print(metadata)


def summarize(directory, output, families, witness):
    seal = lock()
    groups = {(family, mode): [] for family in families for mode in regimes(family)}
    qualified = {key: FAMILIES[key[0]].baseline for key in groups if FAMILIES[key[0]].qualified}
    stage_rows = {key: [] for key in qualified}
    expected = {(family, mode, draw) for family, mode in groups for draw in QUALIFICATION_DRAWS}
    seen = set()
    for path in sorted(directory.rglob("*.jsonl.gz")):
        records = list(read_records(path))
        if read_json(path.with_suffix(".json")) != dict(sha256=file_hash(path), lock=seal, rows=len(records)):
            raise ValueError(f"failed to verify frozen availability shard: {path.name}")
        for row in records:
            family, mode, draw = identity = row["family"], row["regime"], row["draw"]
            if identity not in expected or identity in seen:
                raise ValueError(f"unexpected, duplicate or engineering identity: {identity}")
            learned = row["learner"]
            if learned["spent"] != TOTAL or learned["blocked"] or row["cutoff"] != row["switch"] + RECOVERY:
                raise ValueError(f"invalid budget or cutoff: {identity}")
            if not CHANGE_WINDOW[0] <= row["switch"] <= CHANGE_WINDOW[1]:
                raise ValueError(f"unregistered edit time: {identity}")
            key = family, mode
            upper = oracle_upper(family, mode, draw) if key in qualified else None
            if (row["oracle_upper"] != upper or (key in qualified) != (row["comparator"] is not None)
                or (key in qualified and mode == "actions") != (row["return_control"] is not None)):
                raise ValueError(f"unregistered comparisons: {identity}")
            if key in qualified:
                stage_rows[key].append(describe(row))
            row.pop("learner")
            groups[key].append(row)
            seen.add(identity)
    if seen != expected:
        raise ValueError(f"registered availability panel incomplete, {len(expected - seen)} missing draws")
    cells = [PANEL.aggregate(*key, sorted(rows, key=lambda row: row["draw"])) for key, rows in groups.items()]
    verdict = assessment(cells) if set(families) == set(FAMILIES) else None
    output.mkdir(parents=True, exist_ok=True)
    write_csv(output / "cells.csv", cells)
    write_json(output / "verdict.json", verdict)
    if witness is not None and qualified:
        independent = verified_witness(witness, qualified, WITNESS_DRAWS)
        stages = [stage_cell(*key, stage_rows[key], independent[key], floor, PANEL.qualified)
                  for key, floor in qualified.items()]
        write_csv(output / "transfer-stages.csv", stages)
    print(verdict)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="command", required=True)
    commands.add_parser("matrix")
    for command in ("smoke", "generate"):
        generate_parser = commands.add_parser(command)
        generate_parser.add_argument("--family", choices=FAMILIES, required=True)
        generate_parser.add_argument("--shard", type=int, default=0)
        generate_parser.add_argument("--output", type=Path, required=True)
    report = commands.add_parser("summarize")
    report.add_argument("--family", choices=FAMILIES)
    report.add_argument("--input", type=Path, required=True)
    report.add_argument("--witness", type=Path)
    report.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    if args.command == "matrix":
        lock()
        primary = [dict(family=family, shard=shard) for family, count in SHARDS.items() for shard in range(count)]
        native = [dict(family=family, regime=mode) for family, spec in FAMILIES.items() if spec.qualified for mode in regimes(family)]
        print(json.dumps(dict(primary=dict(include=primary), witness=dict(include=native))))
    elif args.command == "summarize":
        summarize(args.input, args.output, (args.family,) if args.family else tuple(FAMILIES), args.witness)
    else:
        generate(args.family, args.shard, args.output, args.command == "smoke")


if __name__ == "__main__":
    main()
