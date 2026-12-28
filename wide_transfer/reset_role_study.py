"""Verify the registered schedules on complete held-out episode cohorts."""

import argparse
from importlib import import_module
from itertools import product
import json
from pathlib import Path

from confirmatory.study import file_hash, write_csv, write_json
from online_study.__main__ import compressed_records
from wide_transfer.monitored_composition_transfer import LIVE_PROBABILITY, TOTAL
from wide_transfer.monitored_stage_counts import verified_shard
from wide_transfer.panel import REGIMES
from wide_transfer.reset_role_evaluation import schedule, verdict
from wide_transfer.reset_role_schedule import ARMS, HIGH_PROBABILITY, status
from wide_transfer.triggered_audit_evaluation import DRAWS_PER_CELL
from wide_transfer.triggered_audit_transfer import PHASES


def matrix(design):
    """Partition the ordinary laws and the sensor-alias control for each family."""
    design.lock()
    panel = design.PANEL
    qualified = [family for family, spec in panel.families.items() if spec.qualified]
    if (len(qualified) < 3 or panel.controls < 2 or len(design.DRAWS) != DRAWS_PER_CELL
            or design.ENGINEERING in design.DRAWS or set(design.SHARDS) != set(panel.families)
            or any(tuple(panel.regimes(family)) != (*REGIMES, "aliased") for family in qualified)):
        raise ValueError("require held-out families with the registered stale-reading law and disjoint engineering draws")
    jobs = []
    for family, count in design.SHARDS.items():
        if count < 1 or len(design.DRAWS) % count:
            raise ValueError("each shard count must evenly partition the frozen draws")
        jobs.extend(dict(family=family, shard=shard) for shard in range(count))
    return dict(include=sorted(jobs, key=lambda entry: (entry["shard"], entry["family"])))


def validate(panel, row, identity):
    family, regime, draw = identity
    switch, clocks = schedule(f"{panel.namespace}:{family}:{draw}")
    if identity != (row["family"], row["regime"], row["draw"]) or row["switch"] != switch or tuple(row["clocks"]) != clocks:
        raise ValueError(f"wrong identity or evaluation clocks for {identity}")
    learned = row["learned"]
    spec = panel.families[family]
    if not spec.qualified:
        if learned != dict(refused=True, spent=0):
            raise ValueError(f"an outside control entered the environment on {identity}")
        return
    if (learned["refused"] or not TOTAL - spec.horizon - 1 < learned["spent"] <= TOTAL
            or not spec.baseline <= row["baseline"]["minimum"] <= row["baseline"]["value"] <= 1
            or not spec.baseline <= row["witness"] <= 1):
        raise ValueError(f"invalid protected budget or reference on {identity}")
    timeline = learned["timeline"]
    times = [time for time, plan in timeline]
    leases = [time for time, plan in timeline if plan is not None]
    if (tuple(timeline[0]) != (0, None) or times != sorted(set(times)) or times[-1] > learned["spent"]
            or len(leases) > 2 or bool(leases) != (learned["initial"] is not None)
            or [release["time"] for release in learned["releases"]] != leases
            or any(len(release["trusted"]) > 1 or any(type(token) is not int for token in release["trusted"])
                   for release in learned["releases"])):
        raise ValueError(f"the admitted signals do not match the independently audited leases on {identity}")
    seen = [alarm["time"] for alarm in learned["alarms"] if alarm["cause"] == "raw_loss"]
    shadow = learned["shadow_episodes"]
    if (shadow != learned["protected_candidate_episodes"] + len(learned["live_times"])
            or set(learned["roles"]) != set(ARMS) or len(seen) > len(leases)):
        raise ValueError(f"the schedules did not replay the same protected candidate episodes on {identity}")
    for arm in ARMS:
        mask = learned["roles"][arm]
        losses = mask["raw_losses"]
        allowed = (LIVE_PROBABILITY, HIGH_PROBABILITY) if arm == ARMS[1] else (
            LIVE_PROBABILITY if arm == ARMS[0] else HIGH_PROBABILITY,)
        if ([time for time, _ in losses] != seen or any(p not in allowed for _, p in losses)
                or not 0 <= mask["draws"] <= shadow or not set(mask["operational_losses"]).issubset(seen)
                or not (min(allowed) * shadow - 1e-5 <= mask["assignment_total"] <= max(allowed) * shadow + 1e-5)):
            raise ValueError(f"invalid operational loss or role probability on {identity}")
    if set(row["outcomes"]) != set(PHASES):
        raise ValueError(f"missing independent operating assessments on {identity}")
    for phase, clock in zip(PHASES, clocks, strict=True):
        plan, trusted = status(learned, clock)
        outcome = row["outcomes"][phase]
        if (outcome["active"] != (plan is not None) or tuple(outcome["trusted"]) != tuple(trusted)
                or set(outcome["scores"]) != set(ARMS)):
            raise ValueError(f"the assessed scope was not the current certified scope on {identity}")
        for score in outcome["scores"].values():
            if (not 0 <= score["minimum"] <= score["value"] <= 1 or not 0 <= score["displacement"] <= 1
                    or (score["harm"] and (score["minimum"] >= spec.baseline or not score["exposed"]))
                    or (plan is None and score != row["baseline"])):
                raise ValueError(f"invalid independent operating assessment on {identity}")


def generate(design, family, shard, output, engineering):
    seal = design.lock()
    parts = design.SHARDS[family]
    if not 0 <= shard < parts:
        raise ValueError("the shard is outside the registration")
    draws = (design.ENGINEERING,) if engineering else design.DRAWS[shard::parts]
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
        raise ValueError("the operating report requires every registered source shard exactly once")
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
    report_parser.add_argument("--source", required=True, type=Path)
    report_parser.add_argument("--output", required=True, type=Path)
    args = parser.parse_args()
    design = import_module(args.registration)
    if args.operation == "matrix":
        print(json.dumps(matrix(design)))
    elif args.operation == "generate":
        generate(design, args.family, args.shard, args.output, args.engineering)
    else:
        report(design, args.source, args.output)
