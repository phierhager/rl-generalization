"""Generate, validate, and summarize the registered two-edit cohorts."""

import argparse
import json
from pathlib import Path

from confirmatory.study import file_hash, write_csv, write_json
from online_study.__main__ import compressed_records
from wide_transfer import adaptive_novel_panel as design
from wide_transfer.adaptive_repeated_qualification import aggregate, evaluate, schedule
from wide_transfer.monitored_stage_counts import verified_shard


SEQUENCES = ("mask_then_remap", "dynamics_then_goal")
FAMILIES = tuple(family for family, spec in design.FAMILIES.items() if spec.qualified)
DRAWS, SHARDS = range(1057000, 1057256), 32
NAMESPACE = "external-adaptive-repeated-edits"


def matrix():
    design.lock()
    return {"include": [dict(family=f, sequence=s, shard=i) for i in range(SHARDS) for f in FAMILIES for s in SEQUENCES]}


def generate(family, sequence, shard, output):
    seal = design.lock()
    if family not in FAMILIES or sequence not in SEQUENCES or not 0 <= shard < SHARDS:
        raise ValueError("the repeated-edit shard is outside the registration")
    output.mkdir(parents=True, exist_ok=True)
    path = output / f"{family}-{sequence}-{shard}.jsonl.gz"
    subset = DRAWS[shard::SHARDS]
    with compressed_records(path) as write:
        for draw in subset:
            write(evaluate(design, family, sequence, draw, NAMESPACE))
    write_json(path.with_suffix(".json"), dict(sha256=file_hash(path), lock=seal, rows=len(subset)))


def validate(row, family, draw):
    _, first, second, cutoff, first_sample, second_sample = schedule(family, draw, NAMESPACE)
    floor = design.FAMILIES[family].baseline
    expected = dict(first=first, second=second, cutoff=cutoff, first_sample=first_sample, second_sample=second_sample,
                    baseline=floor)
    if any(row[key] != value for key, value in expected.items()) or not floor <= row["feasible"] <= row["maximum"] <= 1:
        raise ValueError("the repeated-edit outcome disagrees with its registered schedule or oracle")
    for key, active_key in zip(("first_value", "sampled", "final"), ("first_active", "sampled_active", "final_active"), strict=True):
        if not floor <= row[key] <= 1 or (not row[active_key] and row[key] != floor):
            raise ValueError("the repeated-edit score disagrees with the released action at its clock")
    for phase, start, stop in ((row["first_phase"], first, second), (row["second_phase"], second, cutoff + 1)):
        if not all(start <= time < stop for time in phase.values() if time is not None):
            raise ValueError("a repeated-edit alarm or repair fell outside its scoring window")
        alarm, repair, proof, repair_proof = (phase[key] for key in ("alarm", "repair", "proof", "repair_proof"))
        if (repair is not None and (alarm is None or alarm > repair) or
                repair_proof is not None and (repair is None or proof is None or max(proof, repair) > repair_proof)):
            raise ValueError("a repair or recertification was recorded before its prerequisite")


def summarize(directory, output):
    seal = design.lock()
    groups = {(family, sequence): [] for family in FAMILIES for sequence in SEQUENCES}
    seen, receipts = set(), []
    for path in sorted(directory.rglob("*.jsonl.gz")):
        family, sequence, label = path.stem.removesuffix(".jsonl").rsplit("-", 2)
        shard = int(label)
        cell = family, sequence
        if cell not in groups or not 0 <= shard < SHARDS:
            raise ValueError(f"unexpected repeated-edit shard {path.name}")
        receipt, records = verified_shard(path, seal)
        receipts.append(dict(family=family, sequence=sequence, file=path.name, **receipt))
        permitted, observed = set(DRAWS[shard::SHARDS]), set()
        for row in records:
            draw = row["draw"]
            identity = family, sequence, draw
            if (row["family"], row["sequence"]) != cell or draw not in permitted or identity in seen:
                raise ValueError(f"invalid repeated-edit identity {identity}")
            validate(row, family, draw)
            observed.add(draw)
            seen.add(identity)
            groups[cell].append(row)
        if observed != permitted:
            raise ValueError(f"incomplete repeated-edit cohort {path.name}")
    expected = len(groups) * len(DRAWS)
    if len(seen) != expected:
        raise ValueError(f"{expected - len(seen)} repeated-edit draws are still missing")
    cells = [aggregate(sorted(rows, key=lambda row: row["draw"]), len(groups)) for rows in groups.values()]
    passed = {target: sum(c["harm_pass"] and c[f"sampled_pass_{target}"] and c[f"final_pass_{target}"]
                          for c in cells) for target in (80, 90)}
    output.mkdir(parents=True, exist_ok=True)
    write_csv(output / "cells.csv", cells)
    write_csv(output / "source-receipts.csv", receipts)
    write_json(output / "verdict.json", dict(cells=len(cells), joint_80=passed[80], joint_90=passed[90],
                                            passed=passed[80] == len(cells)))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="command", required=True)
    commands.add_parser("matrix")
    outcomes = commands.add_parser("generate")
    outcomes.add_argument("--family", required=True)
    outcomes.add_argument("--sequence", required=True)
    outcomes.add_argument("--shard", required=True, type=int)
    outcomes.add_argument("--output", required=True, type=Path)
    complete = commands.add_parser("summarize")
    complete.add_argument("--input", required=True, dest="directory", type=Path)
    complete.add_argument("--output", required=True, type=Path)
    options = vars(parser.parse_args())
    operation = options.pop("command")
    if operation == "matrix":
        print(json.dumps(matrix()))
    elif operation == "generate":
        generate(**options)
    else:
        summarize(**options)
