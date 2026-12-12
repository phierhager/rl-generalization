"""Run the sealed feedback learner on the registered new native families."""

import argparse
import json
from pathlib import Path

from confirmatory.study import file_hash, read_json, write_csv, write_json
from online_study.__main__ import compressed_records, read_records
from wide_transfer.continual_evaluation import CHANGE_WINDOW, RECOVERY, TOTAL
from wide_transfer.certified_feedback_evaluation import FeedbackEvaluation, assessment
from wide_transfer.certified_feedback_panel import FAMILIES, FeedbackEpisodes, oracle_upper, regimes
from wide_transfer.verify import ROOT
from wide_transfer.verify_certified_feedback import verify_certified_feedback


DRAW_BASE, DRAWS, SMOKE_DRAW = 1044000, 256, 1045000
SHARDS = {"space_invaders": 32, "insert_peg": 64, "search_and_rescue": 64, "invaders_unprotected": 8}
PANEL = FeedbackEvaluation("external-certified-feedback", FAMILIES, FeedbackEpisodes, regimes, oracle_upper)


def lock():
    verify_certified_feedback()
    manifest = ROOT / "wide_transfer" / "certified-feedback-panel-lock.json"
    for path, digest in read_json(manifest)["sources"].items():
        if file_hash(ROOT / path) != digest:
            raise ValueError(f"certified feedback panel source changed: {path}")
    return file_hash(manifest)


def generate(family, shard, output, smoke=False):
    digest = lock()
    if not 0 <= shard < SHARDS[family]:
        raise ValueError("unregistered family shard")
    draws = (SMOKE_DRAW,) if smoke else range(DRAW_BASE + shard, DRAW_BASE + DRAWS, SHARDS[family])
    modes = regimes(family)
    output.mkdir(parents=True, exist_ok=True)
    path = output / f"{family}-{shard}.jsonl.gz"
    with compressed_records(path) as write:
        for draw in draws:
            for regime in modes:
                write(PANEL.case(family, regime, draw))
    metadata = dict(sha256=file_hash(path), lock=digest, rows=len(draws) * len(modes))
    write_json(path.with_suffix(".json"), metadata)
    print(metadata)


def summarize(directory, output, families):
    seal = lock()
    groups = {(family, mode): [] for family in families for mode in regimes(family)}
    expected = {(family, mode, draw) for family, mode in groups for draw in range(DRAW_BASE, DRAW_BASE + DRAWS)}
    seen = set()
    for path in sorted(directory.rglob("*.jsonl.gz")):
        rows = list(read_records(path))
        if read_json(path.with_suffix(".json")) != dict(sha256=file_hash(path), lock=seal, rows=len(rows)):
            raise ValueError(f"sealed panel shard mismatch: {path.name}")
        for row in rows:
            family, regime, draw = row["family"], row["regime"], row["draw"]
            identity = family, regime, draw
            if identity not in expected or identity in seen:
                raise ValueError(f"unexpected, duplicate, or engineering draw: {identity}")
            learned = row.pop("learner")
            if learned["spent"] != TOTAL or learned["blocked"] or row["cutoff"] != row["switch"] + RECOVERY:
                raise ValueError(f"invalid budget or cutoff: {identity}")
            if not CHANGE_WINDOW[0] <= row["switch"] <= CHANGE_WINDOW[1]:
                raise ValueError(f"unregistered edit time: {identity}")
            qualified = FAMILIES[family].qualified
            upper = oracle_upper(family, regime, draw) if qualified else None
            matched = qualified and regime == "actions"
            if row["oracle_upper"] != upper or matched != (row["return_control"] is not None):
                raise ValueError(f"invalid oracle or monitor comparison: {identity}")
            if qualified != (row["comparator"] is not None):
                raise ValueError(f"missing or unexpected predecessor comparison: {identity}")
            seen.add(identity)
            groups[family, regime].append(row)
    if seen != expected:
        raise ValueError(f"registered panel incomplete: {len(expected - seen)} missing draws")

    cells = [PANEL.aggregate(*cell, sorted(rows, key=lambda row: row["draw"])) for cell, rows in groups.items()]
    verdict = assessment(cells) if set(families) == set(FAMILIES) else None
    output.mkdir(parents=True, exist_ok=True)
    write_csv(output / "cells.csv", cells)
    write_json(output / "verdict.json", verdict)
    print(verdict)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="command", required=True)
    for mode in ("smoke", "generate"):
        run = commands.add_parser(mode)
        run.add_argument("--family", choices=FAMILIES, required=True)
        run.add_argument("--shard", type=int, default=0)
        run.add_argument("--output", type=Path, required=True)
    report = commands.add_parser("summarize")
    report.add_argument("--family", choices=FAMILIES)
    report.add_argument("--input", type=Path, required=True)
    report.add_argument("--output", type=Path, required=True)
    commands.add_parser("matrix")
    args = parser.parse_args()
    if args.command == "matrix":
        lock()
        print(json.dumps(dict(include=[dict(family=family, shard=shard) for family, count in SHARDS.items()
                                       for shard in range(count)])))
    elif args.command == "summarize":
        summarize(args.input, args.output, (args.family,) if args.family else tuple(FAMILIES))
    else:
        generate(args.family, args.shard, args.output, smoke=args.command == "smoke")


if __name__ == "__main__":
    main()
