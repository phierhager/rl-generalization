"""Run and verify a prospective localized repair comparison."""

import argparse
from importlib import import_module
from itertools import product
import json
from pathlib import Path
from random import Random

from confirmatory.study import file_hash, write_csv, write_json
from online_study.__main__ import compressed_records
from wide_transfer.localized_repair_evaluation import verdict
from wide_transfer.localized_repair_transfer import ARMS
from wide_transfer.monitored_composition_evaluation import live_at
from wide_transfer.monitored_composition_transfer import RECOVERY, SAMPLE_OFFSETS, SWITCH, TOTAL
from wide_transfer.composition_backoff_transfer import MAX_STRESS
from wide_transfer.monitored_stage_counts import verified_shard
from wide_transfer.triggered_audit_study import matrix
from wide_transfer.triggered_audit_transfer import PHASES


def validate(panel, row, identity):
    family, regime, draw = identity
    seed = f"{panel.namespace}:{family}:{draw}"
    switch = Random(f"change:{seed}").randint(*SWITCH)
    clocks = (switch + Random(f"sample:{seed}").randrange(*SAMPLE_OFFSETS), switch + RECOVERY)
    arms = row["arms"]
    if (identity != (row["family"], row["regime"], row["draw"]) or row["switch"] != switch
            or tuple(row["clocks"]) != clocks or set(arms) != set(ARMS)):
        raise ValueError(f"the source identity or blinded edit schedule disagreed on {identity}")
    spec = panel.families[family]
    if not spec.qualified:
        if any(arm != dict(refused=True, spent=0) for arm in arms.values()):
            raise ValueError(f"a control with unverified protection entered the simulator on {identity}")
        return
    if not (spec.baseline <= row["baseline"]["minimum"] <= row["baseline"]["value"] <= 1.
            and spec.baseline <= row["witness"] <= 1.):
        raise ValueError(f"the independently assessed reference or witness was invalid on {identity}")
    a, b = (arms[name] for name in ARMS)
    if (a["initial"] != b["initial"] or a["single"] != b["single"]
            or a["alarms"][:1] != b["alarms"][:1]):
        raise ValueError(f"initial learning or the proposed repair disagreed across arms on {identity}")
    for name, arm in arms.items():
        if arm["refused"] or not TOTAL - spec.horizon - 1 < arm["spent"] <= TOTAL:
            raise ValueError(f"a monitoring arm used an improper interaction budget on {identity}")
        timeline, alarms, repair = arm["timeline"], arm["alarms"], arm["repair"]
        times = [time for time, _ in timeline]
        if tuple(timeline[0]) != (0, None) or times != sorted(set(times)) or times[-1] > arm["spent"]:
            raise ValueError(f"missing or unordered deployment states on {identity}")
        leases = [(time, plan) for time, plan in timeline if plan is not None]
        if (bool(leases) != (arm["initial"] is not None) or len(leases) > 2
                or (leases and (leases[0][0] > 28672 or leases[0][1] != arm["initial"]))
                or len(alarms) > len(leases)):
            raise ValueError(f"unverified initial or repeated release on {identity}")
        loss_times = [event["time"] for event in alarms if event["cause"] == "raw_loss" and event["operational"]]
        if (loss_times != arm["live_losses"] or any(time not in arm["live_times"] for time in loss_times)
                or any(not 0 < time <= arm["spent"] for time in arm["live_times"])
                or arm["live_times"] != sorted(set(arm["live_times"]))
                or not 0 <= len(arm["live_times"]) + arm["protected_candidate_episodes"] <= arm["monitored_episodes"]
                or arm["protected_losses"] != sum(event["cause"] == "raw_loss" and not event["operational"] for event in alarms)):
            raise ValueError(f"operational or protected loss accounting disagreed on {identity}")
        if any(event["cause"] not in ("raw_loss", "return") or live_at(timeline, event["time"]) is not None
               or live_at(timeline, event["time"] - 1) is None for event in alarms):
            raise ValueError(f"an alarm failed to withdraw its active lease on {identity}")
        if repair is not None:
            if (not alarms or repair["start"] != alarms[0]["time"] or not 0 <= repair["start"] <= repair["finish"] <= arm["spent"]
                    or (repair["approved"] and (len(leases) != 2 or leases[-1] != (repair["finish"], repair["proposed"])))
                    or (not repair["approved"] and len(leases) != 1)):
                raise ValueError(f"repair was not independently audited after withdrawal on {identity}")
            dropped, readings = repair["dropped"], repair["stress_returns"]
            if dropped is None:
                if readings or repair["proposed"] != arm["single"]:
                    raise ValueError(f"the single fallback changed before certification on {identity}")
            else:
                retained = [decision for decision in arm["initial"] if decision[0] != dropped]
                if (name != ARMS[1] or len(retained) != 2 or not 1 <= len(readings) <= MAX_STRESS
                        or alarms[0]["cause"] != "raw_loss"
                        or any(not 0 <= value <= 1 for value in readings)
                        or any(value < spec.baseline for value in readings[:-1])):
                    raise ValueError(f"the localized repair used unsupported changes on {identity}")
                failed = readings[-1] < spec.baseline
                expected = arm["single"] if failed else retained
                if list(repair["proposed"]) != list(expected) or (not failed and len(readings) != MAX_STRESS):
                    raise ValueError(f"the repair disagreed with its protected stress outcomes on {identity}")
        elif len(leases) > 1:
            raise ValueError(f"an unaudited repaired lease was recorded on {identity}")
        if set(arm["scores"]) != set(PHASES):
            raise ValueError(f"the monitoring result did not score both registered clocks on {identity}")
        for phase, clock in zip(PHASES, clocks, strict=True):
            plan = live_at(timeline, clock)
            outcome = arm["scores"][phase]
            if (outcome["active"] != (plan is not None)
                    or not 0 <= outcome["minimum"] <= outcome["value"] <= 1.
                    or not 0 <= outcome["commands_changed"] <= len(plan or ())
                    or (plan is None and outcome != dict(row["baseline"], active=False))):
                raise ValueError(f"the independently scored controller did not match its lease on {identity}")


def generate(design, family, shard, output, engineering=False):
    seal = design.lock()
    parts = design.SHARDS[family]
    if not 0 <= shard < parts:
        raise ValueError("the shard is outside the registration")
    draws = (design.ENGINEERING,) if engineering else design.DRAWS[shard::parts]
    regimes = design.regimes(family)
    output.mkdir(parents=True, exist_ok=True)
    path = output / f"{family}-{shard}.jsonl.gz"
    with compressed_records(path) as write:
        for regime, draw in product(regimes, draws):
            row = design.PANEL.case(family, regime, draw)
            validate(design.PANEL, row, (family, regime, draw))
            write(row)
    write_json(path.with_suffix(".json"), dict(lock=seal, rows=len(draws) * len(regimes), sha256=file_hash(path)))


def report(design, source, output):
    seal = design.lock()
    prescribed = {f"{job['family']}-{job['shard']}.jsonl.gz": job for job in matrix(design)["include"]}
    paths = sorted(source.rglob("*.jsonl.gz"))
    if len(paths) != len(prescribed) or {path.name for path in paths} != set(prescribed):
        raise ValueError("the report requires every original registered shard exactly once")
    groups = {(family, regime): [] for family in design.SHARDS for regime in design.regimes(family)}
    receipts = []
    for path in paths:
        job = prescribed[path.name]
        family, shard = job["family"], job["shard"]
        receipt, rows = verified_shard(path, seal)
        roster = set(product((family,), design.regimes(family), design.DRAWS[shard::design.SHARDS[family]]))
        for row in rows:
            identity = row["family"], row["regime"], row["draw"]
            if identity not in roster:
                raise ValueError(f"unexpected or duplicated original outcome {identity}")
            roster.remove(identity)
            validate(design.PANEL, row, identity)
            groups[identity[:2]].append(row)
        if roster:
            raise ValueError(f"missing registered outcomes in {path.name}")
        receipts.append(dict(file=path.name, **receipt))
    cells = [cell for (family, regime), rows in groups.items()
             for cell in design.PANEL.aggregate(family, regime, sorted(rows, key=lambda row: row["draw"]))]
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
    summary.add_argument("--source", type=Path, required=True)
    summary.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    design = import_module(args.registration)
    if args.operation == "matrix":
        print(json.dumps(matrix(design)))
    elif args.operation == "generate":
        generate(design, args.family, args.shard, args.output, args.engineering)
    else:
        report(design, args.source, args.output)
