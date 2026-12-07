"""Generate and verify sealed relative feedback cohorts."""

import argparse
from importlib import import_module
from pathlib import Path

from confirmatory.study import file_hash, write_csv, write_json
from online_study.__main__ import compressed_records
from wide_transfer.certified_feedback_switch_evaluation import assessment
from wide_transfer.continual_evaluation import CHANGE_WINDOW, EARLY, RECOVERY, TOTAL
from wide_transfer.monitored_stage_counts import checkpoint_changes, stage_counts, stage_flags, verified_shard
from wide_transfer.study import ticket_at


DRAWS = range(1056500, 1056756)
WITNESS_DRAWS = range(1056800, 1056864)
ENGINEERING_DRAW = 1056900


def matrix(design):
    design.lock()
    entries = []
    if set(design.SHARDS) != set(design.PANEL.families):
        raise ValueError("the registration needs a shard count for every family")
    for family, count in design.SHARDS.items():
        if count < 1 or len(DRAWS) % count:
            raise ValueError("registered shards must partition the frozen draws evenly")
        entries.extend(dict(family=family, shard=shard) for shard in range(count))
    return dict(include=entries)


def generate(design, family, shard, output, smoke):
    seal = design.lock()
    count = design.SHARDS[family]
    if not 0 <= shard < count:
        raise ValueError("the shard is outside the registered partition")
    draws = (ENGINEERING_DRAW,) if smoke else DRAWS[shard::count]
    modes = design.PANEL.regimes(family)
    output.mkdir(parents=True, exist_ok=True)
    path = output / f"{family}-{shard}.jsonl.gz"
    with compressed_records(path) as write:
        for draw in draws:
            for regime in modes:
                write(design.PANEL.case(family, regime, draw))
    write_json(path.with_suffix(".json"), dict(sha256=file_hash(path), lock=seal, rows=len(draws) * len(modes)))


def report(design, directory, output, family=None):
    seal = design.lock()
    panel = design.PANEL
    families = (family,) if family is not None else tuple(panel.families)
    grouped = {(key, regime): [] for key in families for regime in panel.regimes(key)}
    stages = {key: {mode: [] for mode in panel.regimes(key)} for key in families if panel.families[key].qualified}
    seen, receipts = set(), []
    for path in sorted(directory.rglob("*.jsonl.gz")):
        key, label = path.stem.removesuffix(".jsonl").rsplit("-", 1)
        if key not in families:
            continue
        index, partitions = int(label), design.SHARDS[key]
        if not 0 <= index < partitions:
            raise ValueError(f"the shard has no registered partition: {path.name}")
        receipt, records = verified_shard(path, seal)
        receipts.append(dict(family=key, file=path.name, **receipt))
        permitted = {(key, mode, draw) for mode in panel.regimes(key) for draw in DRAWS[index::partitions]}
        identities = set()
        for row in records:
            identity = row["family"], row["regime"], row["draw"]
            learner, switch, cutoff = (row[k] for k in ("learner", "switch", "cutoff"))
            if (identity not in permitted or identity in seen or learner["spent"] != TOTAL or learner["blocked"]
                    or not CHANGE_WINDOW[0] <= switch <= CHANGE_WINDOW[1] or cutoff != switch + RECOVERY):
                raise ValueError(f"unregistered trial identity or interaction budget: {identity}")
            if panel.families[key].qualified:
                floor = panel.families[key].baseline
                clock, interval = row["clock"], row["attainable_oracle"]
                if (not switch + EARLY <= clock["time"] <= cutoff or not 0 <= clock["value"] <= 1
                        or not floor <= interval["lower"] <= interval["upper"] <= 1
                        or clock["policy"] != ticket_at(learner["tickets"], clock["time"])
                        or (clock["policy"] is None and clock["value"] != floor)):
                    raise ValueError(f"invalid oracle or recovery-clock evidence: {identity}")
                stages[key][identity[1]].append(stage_flags(row, floor))
            row.pop("learner")
            grouped[identity[:2]].append(row)
            identities.add(identity)
            seen.add(identity)
        if identities != permitted:
            raise ValueError(f"the registered shard is incomplete: {path.name}")
    expected = {(key, mode, draw) for key, mode in grouped for draw in DRAWS}
    if seen != expected:
        raise ValueError(f"{len(expected - seen)} registered assessments are still missing")

    cells = [panel.aggregate(key, mode, sorted(rows, key=lambda r: r["draw"])) for (key, mode), rows in grouped.items()]
    summary = []
    for key in families:
        selected = [row for row in cells if row["family"] == key]
        summary.append(dict(family=key, **assessment(selected)))
    output.mkdir(parents=True, exist_ok=True)
    write_csv(output / "cells.csv", cells)
    write_csv(output / "source-receipts.csv", receipts)
    write_csv(output / "family-verdicts.csv", summary)
    if stages:
        conditional, gain, changes = [], [], []
        for key, modes in stages.items():
            stage, checkpoint = stage_counts("relative_feedback", key, modes)
            conditional.extend(stage)
            gain.extend(checkpoint)
            changes.extend(checkpoint_changes("relative_feedback", key, modes, panel.families[key].baseline))
        write_csv(output / "conditional-stages.csv", conditional)
        write_csv(output / "availability-and-gain.csv", gain)
        write_csv(output / "checkpoint-changes.csv", changes)
    write_json(output / "verdict.json", assessment(cells))


if __name__ == "__main__":
    import json

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--registration", required=True)
    operations = parser.add_subparsers(dest="operation", required=True)
    operations.add_parser("matrix")
    run = operations.add_parser("generate")
    run.add_argument("--family", required=True)
    run.add_argument("--shard", type=int, required=True)
    run.add_argument("--output", type=Path, required=True)
    run.add_argument("--smoke", action="store_true")
    summarize = operations.add_parser("summarize")
    summarize.add_argument("--family")
    summarize.add_argument("--input", type=Path, required=True)
    summarize.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    design = import_module(args.registration)
    if args.operation == "matrix":
        print(json.dumps(matrix(design)))
    elif args.operation == "generate":
        generate(design, args.family, args.shard, args.output, args.smoke)
    else:
        report(design, args.input, args.output, args.family)
