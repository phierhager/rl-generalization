"""Run one sealed paired response-repair panel and verify its original shard receipts."""

import argparse
from importlib import import_module
from itertools import product
import json
from pathlib import Path
from random import Random

from confirmatory.study import file_hash, write_csv, write_json
from online_study.__main__ import compressed_records
from wide_transfer.continual_evaluation import CHANGE_WINDOW, EARLY, RECOVERY, TOTAL
from wide_transfer.monitored_stage_counts import verified_shard
from wide_transfer.partial_transport_evaluation import ARMS_REPAIR, CHECKPOINTS, DRAW_COUNT, verdict


def matrix(design):
    design.lock()
    qualified = [family for family, spec in design.PANEL.families.items() if spec.qualified]
    if (len(qualified) < 3 or len(design.DRAWS) != DRAW_COUNT or design.ENGINEERING in design.DRAWS
            or set(design.SHARDS) != set(design.PANEL.families) or not design.PANEL.controls):
        raise ValueError("the task registration is missing families, refusal controls or fresh draws")
    entries = []
    for family, count in design.SHARDS.items():
        if count < 1 or len(design.DRAWS) % count:
            raise ValueError("the frozen draws must be partitioned evenly")
        entries.extend(dict(family=family, shard=shard) for shard in range(count))
    return dict(include=sorted(entries, key=lambda item: (item["shard"], item["family"])))


def generate(design, family, shard, output, engineering=False):
    seal = design.lock()
    count = design.SHARDS[family]
    if not 0 <= shard < count:
        raise ValueError("the shard is outside the registered partition")
    draws = (design.ENGINEERING,) if engineering else design.DRAWS[shard::count]
    laws = design.PANEL.regimes(family)
    output.mkdir(parents=True, exist_ok=True)
    path = output / f"{family}-{shard}.jsonl.gz"
    with compressed_records(path) as write:
        for draw, regime in product(draws, laws):
            write(design.PANEL.case(family, regime, draw))
    write_json(path.with_suffix(".json"), dict(sha256=file_hash(path), lock=seal, rows=len(draws) * len(laws)))


def validate(panel, row, identity):
    family, regime, draw = identity
    seed = f"{panel.namespace}:{family}:{draw}"
    switch = Random(f"change:{seed}").randint(*CHANGE_WINDOW)
    sampled = switch + Random(f"independent-recovery-clock:{seed}").randint(EARLY, RECOVERY)
    if row["switch"] != switch or row["clocks"] != dict(sampled=sampled, final=switch + RECOVERY):
        raise ValueError(f"the scored clocks differ from the registration for {identity}")
    if set(row["arms"]) != set(ARMS_REPAIR) or len({arm["initial"] for arm in row["arms"].values()}) != 1:
        raise ValueError(f"the matched arm set or common initial policy differs for {identity}")
    spec = panel.families[family]
    if spec.qualified:
        feasible, upper = row["oracle"]
        if not spec.baseline <= feasible <= upper <= 1:
            raise ValueError(f"invalid oracle bracket for {identity}")
    elif row["oracle"] is not None:
        raise ValueError(f"a refusal control cannot qualify an oracle gate for {identity}")
    for name, arm in row["arms"].items():
        assessment = arm["assessment"]
        if (arm["spent"] != TOTAL or arm["blocked"] or set(assessment) != (set(CHECKPOINTS) if spec.qualified else set())
                or (name == ARMS_REPAIR[0] and (arm["offered"] or arm["mixtures"])) or arm["mixtures"] > arm["offered"]
                or arm["offered"] > arm["repairs"]):
            raise ValueError(f"the reported budget, assessments or repair stage is invalid for {identity}")
        for result in assessment.values():
            if (not spec.baseline <= result["value"] <= 1 or not 0 <= result["substitution"] <= 1
                    or (name == ARMS_REPAIR[0] and result["substitution"])
                    or (result["policy"] is None and (result["value"] != spec.baseline or result["substitution"]))):
                raise ValueError(f"invalid independent assessment for {identity}")


def report(design, source, output):
    planned = matrix(design)["include"]
    registered = {f"{job['family']}-{job['shard']}.jsonl.gz": (job["family"], job["shard"]) for job in planned}
    paths = sorted(source.rglob("*.jsonl.gz"))
    if len(paths) != len(registered) or {path.name for path in paths} != set(registered):
        raise ValueError("the report needs exactly one original archive per registered shard")
    seal, panel = design.lock(), design.PANEL
    grouped = {(family, regime): [] for family in panel.families for regime in panel.regimes(family)}
    receipts = []
    for path in paths:
        family, shard = registered[path.name]
        receipt, records = verified_shard(path, seal)
        draws = design.DRAWS[shard::design.SHARDS[family]]
        expected = set(product((family,), panel.regimes(family), draws))
        for row in records:
            identity = row["family"], row["regime"], row["draw"]
            if identity not in expected:
                raise ValueError(f"unexpected or duplicated outcome {identity} in {path.name}")
            expected.remove(identity)
            validate(panel, row, identity)
            grouped[identity[:2]].append(row)
        if expected:
            raise ValueError(f"incomplete registered partition in {path.name}")
        receipts.append(dict(file=path.name, **receipt))
    cells = [cell for (family, regime), rows in grouped.items()
             for cell in panel.aggregate_pair(family, regime, sorted(rows, key=lambda row: row["draw"]))]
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
