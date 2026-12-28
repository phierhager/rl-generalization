"""Run and check the prospective streaming-comparison qualification."""

import argparse
from importlib import import_module
from itertools import product
import json
from pathlib import Path

from confirmatory.study import file_hash, write_csv, write_json
from online_study.__main__ import compressed_records
from wide_transfer.stream_bank_evaluation import OUTER_DRAWS, verdict
from wide_transfer.stream_bank_transfer import ARMS
from wide_transfer.monitored_stage_counts import verified_shard
from wide_transfer.relative_monitor_evaluation import REVERSAL_MARGIN
from wide_transfer.relative_monitor_study import validate_arm
from wide_transfer.relative_monitor_transfer import ARMS as MONITOR_ARMS
from wide_transfer.repair_bank import FINAL_ROUNDS, MAX_PROPOSALS, MAX_SCREEN, SCREEN_ROUNDS
from wide_transfer.reset_role_evaluation import schedule
from wide_transfer.panel import REGIMES


def matrix(design):
    design.lock()
    panel = design.PANEL
    qualified = [family for family, spec in panel.families.items() if spec.qualified]
    if (len(qualified) < 3 or panel.controls < 2 or len(design.DRAWS) != OUTER_DRAWS
            or design.ENGINEERING in design.DRAWS or set(design.SHARDS) != set(panel.families)
            or any(tuple(panel.regimes(family)) != REGIMES for family in qualified)):
        raise ValueError("require the powered held-out roster and disjoint engineering draws")
    jobs = []
    for family, count in design.SHARDS.items():
        if count < 1 or len(design.DRAWS) % count:
            raise ValueError("each shard count must evenly partition the registered draws")
        jobs.extend(dict(family=family, shard=shard) for shard in range(count))
    return dict(include=sorted(jobs, key=lambda entry: (entry["shard"], entry["family"])))


def validate(panel, row, identity):
    family, regime, draw = identity
    switch, clocks = schedule(f"{panel.namespace}:{family}:{draw}")
    arms = row["arms"]
    if (identity != (row["family"], row["regime"], row["draw"]) or row["switch"] != switch
            or tuple(row["clocks"]) != clocks or set(arms) != set(ARMS)):
        raise ValueError(f"the identities, arms, or hidden clocks failed verification on {identity}")
    spec = panel.families[family]
    if not spec.qualified:
        if any(arm != dict(refused=True, spent=0) for arm in arms.values()):
            raise ValueError(f"an unprotected control issued commands on {identity}")
        return
    baseline = row["baseline"]
    if not spec.baseline <= baseline["minimum"] <= baseline["value"] <= 1. or not spec.baseline <= row["witness"] <= 1.:
        raise ValueError(f"the independently measured reference or witness was invalid on {identity}")
    a, b = (arms[name] for name in ARMS)
    if a["initial"] != b["initial"] or a["single"] != b["single"]:
        raise ValueError(f"the two monitors changed shared initial discovery on {identity}")
    if a["alarms"][:1] != b["alarms"][:1]:
        first = min((event for arm in (a, b) for event in arm["alarms"][:1]), key=lambda event: event["time"])
        if first["cause"] != "relative":
            raise ValueError(f"the two paths diverged outside the comparative monitor on {identity}")
    prior, current = row["incumbent_prior"], row["incumbent_current"]
    if a["initial"] is None:
        if prior is not None or current is not None or row["nonfalling_reversal"]:
            raise ValueError(f"an absent controller received an independent score on {identity}")
    elif (not 0 <= prior <= 1 or not 0 <= current <= 1
          or row["nonfalling_reversal"] != (current >= prior and baseline["value"] - current >= REVERSAL_MARGIN)):
        raise ValueError(f"the independently assessed reversal was invalid on {identity}")
    for arm in arms.values():
        validate_arm(arm, MONITOR_ARMS[1], clocks, baseline, spec, identity)
        repair = arm["repair"]
        if repair is None:
            continue
        selection = repair["selection"]
        needed = arm["alarms"][0]["cause"] == "relative"
        if needed != (selection is not None):
            raise ValueError(f"the repair used the candidate bank outside its scheduled trigger on {identity}")
        if selection is None:
            continue
        proposals, episodes = selection["proposals"], selection["episodes"]
        allocated = (proposals + 1) * SCREEN_ROUNDS + (2 * FINAL_ROUNDS if selection["stage_two"] else 0)
        if (not 0 <= selection["viable"] <= proposals <= MAX_PROPOSALS or not 0 <= episodes <= MAX_SCREEN
                or (episodes and episodes != allocated) or repair["stress_returns"] or repair["dropped"] is not None
                or (selection["composite"] and (not selection["stage_two"] or len(repair["proposed"]) < 2))):
            raise ValueError(f"the charged screen breached the prospective evidence allocation on {identity}")


def generate(design, family, shard, output, engineering):
    seal = design.lock()
    count = design.SHARDS[family]
    if not 0 <= shard < count:
        raise ValueError("the shard is outside the frozen register")
    draws = (design.ENGINEERING,) if engineering else design.DRAWS[shard::count]
    regimes = design.regimes(family)
    output.mkdir(parents=True, exist_ok=True)
    path = output / f"{family}-{shard}.jsonl.gz"
    with compressed_records(path) as save:
        for regime, draw in product(regimes, draws):
            row = design.PANEL.case(family, regime, draw)
            validate(design.PANEL, row, (family, regime, draw))
            save(row)
    write_json(path.with_suffix(".json"), dict(lock=seal, rows=len(draws) * len(regimes), sha256=file_hash(path)))


def report(design, source, output):
    seal = design.lock()
    prescribed = {f"{job['family']}-{job['shard']}.jsonl.gz": job for job in matrix(design)["include"]}
    paths = sorted(source.rglob("*.jsonl.gz"))
    if len(paths) != len(prescribed) or {path.name for path in paths} != set(prescribed):
        raise ValueError("streaming monitor reporting requires every registered source shard exactly once")
    groups = {(family, law): [] for family in design.SHARDS for law in design.regimes(family)}
    receipts = []
    for path in paths:
        job = prescribed[path.name]
        family, shard = job["family"], job["shard"]
        receipt, rows = verified_shard(path, seal)
        remaining = set(product((family,), design.regimes(family), design.DRAWS[shard::design.SHARDS[family]]))
        for row in rows:
            identity = row["family"], row["regime"], row["draw"]
            if identity not in remaining:
                raise ValueError(f"unexpected or duplicate registered identity {identity}")
            remaining.remove(identity)
            validate(design.PANEL, row, identity)
            groups[identity[:2]].append(row)
        if remaining:
            raise ValueError(f"missing registered draws in {path.name}")
        receipts.append(dict(file=path.name, **receipt))
    cells = [cell for identity, rows in groups.items()
             for cell in design.PANEL.aggregate(*identity, sorted(rows, key=lambda row: row["draw"]))]
    output.mkdir(parents=True, exist_ok=True)
    write_csv(output / "cells.csv", cells)
    write_csv(output / "source-receipts.csv", receipts)
    write_json(output / "verdict.json", verdict(cells))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--registration", required=True)
    commands = parser.add_subparsers(dest="operation", required=True)
    commands.add_parser("matrix")
    generate_parser = commands.add_parser("generate")
    generate_parser.add_argument("--family", required=True)
    generate_parser.add_argument("--shard", required=True, type=int)
    generate_parser.add_argument("--output", required=True, type=Path)
    generate_parser.add_argument("--engineering", action="store_true")
    report_parser = commands.add_parser("report")
    report_parser.add_argument("--source", type=Path, required=True)
    report_parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    design = import_module(args.registration)
    if args.operation == "matrix":
        print(json.dumps(matrix(design)))
    elif args.operation == "generate":
        generate(design, args.family, args.shard, args.output, args.engineering)
    else:
        report(design, args.source, args.output)
