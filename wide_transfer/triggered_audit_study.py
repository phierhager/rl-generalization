"""Run and verify one preregistered first-disagreement comparison."""

import argparse
from importlib import import_module
from itertools import product
import json
from pathlib import Path
from random import Random

from confirmatory.study import file_hash, write_csv, write_json
from online_study.__main__ import compressed_records
from wide_transfer.monitored_stage_counts import verified_shard
from wide_transfer.panel import REGIMES
from wide_transfer.triggered_audit_evaluation import CHANGE_WINDOW, DRAWS_PER_CELL, verdict
from wide_transfer.triggered_audit_transfer import ARMS, CLOCK, MIN_GAIN, PHASES, RISK


def matrix(design):
    design.lock()
    panel = design.PANEL
    qualified = [family for family, spec in panel.families.items() if spec.qualified]
    if (len(qualified) < 3 or panel.controls < 2 or len(design.DRAWS) != DRAWS_PER_CELL or design.ENGINEERING in design.DRAWS
            or set(design.SHARDS) != set(panel.families) or any(tuple(panel.regimes(family)) != REGIMES for family in qualified)):
        raise ValueError("register three or more fully held-out families, refusal controls and disjoint engineering draws")
    jobs = []
    for family, count in design.SHARDS.items():
        if count < 1 or len(design.DRAWS) % count:
            raise ValueError("each shard count must evenly partition the frozen draws")
        jobs.extend(dict(family=family, shard=shard) for shard in range(count))
    return dict(include=sorted(jobs, key=lambda entry: (entry["shard"], entry["family"])))


def generate(design, family, shard, output, engineering=False):
    seal = design.lock()
    parts = design.SHARDS[family]
    if not 0 <= shard < parts:
        raise ValueError("the specified shard is outside this registration")
    draws = (design.ENGINEERING,) if engineering else design.DRAWS[shard::parts]
    modes = design.PANEL.regimes(family)
    output.mkdir(parents=True, exist_ok=True)
    path = output / f"{family}-{shard}.jsonl.gz"
    with compressed_records(path) as write:
        for draw, law in product(draws, modes):
            row = design.PANEL.case(family, law, draw)
            validate(design.PANEL, row, (family, law, draw))
            write(row)
    write_json(path.with_suffix(".json"), dict(lock=seal, rows=len(draws) * len(modes), sha256=file_hash(path)))


def validate(panel, row, identity):
    family, _, draw = identity
    start = f"{panel.namespace}:{family}:{draw}"
    switch = Random(f"change:{start}").randint(*CHANGE_WINDOW)
    if row["switch"] != switch:
        raise ValueError(f"the edit clock disagreed with the registration on {identity}")
    spec = panel.families[family]
    if not spec.qualified:
        if not row["refused"] or row["spent"] != 0 or "gates" in row:
            raise ValueError(f"a refusal control entered the charged pipeline on {identity}")
        return
    if (row["refused"] or not 0 <= row["spent"] <= 28672 or not switch <= row["withdrawal"] <= switch + 64
            or not 0 <= row["candidate"]["value"] <= 1 or not spec.baseline <= row["baseline"]["minimum"] <= row["baseline"]["value"] <= 1
            or not spec.baseline <= row["witness"] <= 1):
        raise ValueError(f"the protected recovery or feasible score is invalid on {identity}")
    gates = row["gates"]
    if row["template"] is None:
        if gates or row["candidate"] != row["baseline"]:
            raise ValueError(f"a nonexistent proposal was measured on {identity}")
        return
    if set(gates) != set(PHASES) or not row["withdrawal"] < gates["sampled"]["time"] < gates["final"]["time"] == row["withdrawal"] + row["spent"]:
        raise ValueError(f"the matched evidence clocks are invalid on {identity}")
    sampled = Random(f"audit-checkpoint:{start}").randrange(*CLOCK)
    for phase, count in zip(PHASES, (sampled, CLOCK[1]), strict=True):
        gate = gates[phase]
        if not 0 <= gate["disagreement"] <= count:
            raise ValueError(f"disagreements exceed available observations on {identity}")
        for arm in ARMS:
            bound = gate[arm]
            if (not 0 <= bound["displacement_lower"] <= 1 or not 0 <= bound["harm_upper"] <= 1
                    or not 0 <= bound["conditional_harm_upper"] <= 1 or not -1 <= bound["lower_gain"] <= 1):
                raise ValueError(f"the reported bounds are outside the registered range on {identity}")
            if bound["approved"] and (bound["lower_gain"] < MIN_GAIN or max(bound["harm_upper"], bound["conditional_harm_upper"]) > RISK):
                raise ValueError(f"release disagreed with a registered certificate on {identity}")


def report(design, source, output):
    seal, panel = design.lock(), design.PANEL
    prescribed = {f"{job['family']}-{job['shard']}.jsonl.gz": job for job in matrix(design)["include"]}
    paths = sorted(source.rglob("*.jsonl.gz"))
    if len(paths) != len(prescribed) or {path.name for path in paths} != set(prescribed):
        raise ValueError("the report requires every original registered shard exactly once")
    grouped = {(family, regime): [] for family in panel.families for regime in panel.regimes(family)}
    receipts = []
    for path in paths:
        job = prescribed[path.name]
        family, shard = job["family"], job["shard"]
        receipt, rows = verified_shard(path, seal)
        expected = set(product((family,), panel.regimes(family), design.DRAWS[shard::design.SHARDS[family]]))
        for row in rows:
            identity = row["family"], row["regime"], row["draw"]
            if identity not in expected:
                raise ValueError(f"unexpected or duplicated registered identity {identity}")
            expected.remove(identity)
            validate(panel, row, identity)
            grouped[identity[:2]].append(row)
        if expected:
            raise ValueError(f"missing original outcomes for {path.name}")
        receipts.append(dict(file=path.name, **receipt))
    cells = [cell for (family, regime), rows in grouped.items()
             for cell in panel.aggregate(family, regime, sorted(rows, key=lambda row: row["draw"]))]
    output.mkdir(parents=True, exist_ok=True)
    write_csv(output / "cells.csv", cells)
    write_csv(output / "source-receipts.csv", receipts)
    write_json(output / "verdict.json", verdict(cells))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--registration", required=True)
    commands = parser.add_subparsers(dest="operation", required=True)
    commands.add_parser("matrix")
    worker = commands.add_parser("generate")
    worker.add_argument("--family", required=True)
    worker.add_argument("--shard", required=True, type=int)
    worker.add_argument("--output", required=True, type=Path)
    worker.add_argument("--engineering", action="store_true")
    summary = commands.add_parser("report")
    summary.add_argument("--source", required=True, type=Path)
    summary.add_argument("--output", required=True, type=Path)
    args = parser.parse_args()
    design = import_module(args.registration)
    if args.operation == "matrix":
        print(json.dumps(matrix(design)))
    elif args.operation == "generate":
        generate(design, args.family, args.shard, args.output, args.engineering)
    else:
        report(design, args.source, args.output)
