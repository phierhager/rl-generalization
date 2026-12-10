"""Run the frozen comparative-monitor panel and verify every registered draw."""

import argparse
from importlib import import_module
from itertools import product
import json
from pathlib import Path
from random import Random

from confirmatory.study import file_hash, write_csv, write_json
from online_study.__main__ import compressed_records
from wide_transfer.monitored_composition_evaluation import live_at
from wide_transfer.monitored_composition_transfer import RECOVERY, SAMPLE_OFFSETS, SWITCH, TOTAL
from wide_transfer.monitored_stage_counts import verified_shard
from wide_transfer.relative_monitor_evaluation import REVERSAL_MARGIN, verdict
from wide_transfer.relative_monitor_transfer import ARMS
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
        raise ValueError(f"the monitoring arms used different initial evidence on {identity}")
    if a["alarms"][:1] != b["alarms"][:1]:
        if (not b["alarms"] or b["alarms"][0]["cause"] != "relative"
                or (a["alarms"] and b["alarms"][0]["time"] >= a["alarms"][0]["time"])):
            raise ValueError(f"the paired paths diverged before a comparative alarm on {identity}")
    prior, current = row["incumbent_prior"], row["incumbent_current"]
    if a["initial"] is None:
        if prior is not None or current is not None or row["nonfalling_reversal"]:
            raise ValueError(f"an absent controller received an independent score on {identity}")
    elif (not 0 <= prior <= 1 or not 0 <= current <= 1
          or row["nonfalling_reversal"] != (current >= prior and baseline["value"] - current >= REVERSAL_MARGIN)):
        raise ValueError(f"the independently assessed reversal was invalid on {identity}")
    for name in ARMS:
        validate_arm(arms[name], name, clocks, baseline, spec, identity)


def validate_arm(arm, name, clocks, baseline, spec, identity):
    timeline, alarms, repair = arm["timeline"], arm["alarms"], arm["repair"]
    times = [time for time, _ in timeline]
    leases = [(time, plan) for time, plan in timeline if plan is not None]
    if (arm["refused"] or not TOTAL - 2 * (spec.horizon + 1) < arm["spent"] <= TOTAL
            or tuple(timeline[0]) != (0, None) or times != sorted(set(times)) or times[-1] > arm["spent"]
            or bool(leases) != (arm["initial"] is not None) or len(leases) > 2 or len(alarms) > len(leases)):
        raise ValueError(f"the protected budget or active leases did not verify on {identity}")
    if any(event["cause"] not in ("raw_loss", "return", "relative") or (name == ARMS[0] and event["cause"] == "relative")
           or live_at(timeline, event["time"]) is not None or live_at(timeline, event["time"] - 1) is None for event in alarms):
        raise ValueError(f"an invalid report failed to withdraw the audited controller on {identity}")
    raw_live = [event["time"] for event in alarms if event["cause"] == "raw_loss" and event["operational"]]
    if (arm["live_losses"] != raw_live or any(time not in arm["live_times"] for time in raw_live)
            or arm["live_times"] != sorted(set(arm["live_times"]))
            or len(arm["live_times"]) + arm["protected_candidate_episodes"] + arm["paired_reference_episodes"]
            > arm["monitored_episodes"]):
        raise ValueError(f"the role, raw losses, or paired probe costs were inconsistent on {identity}")
    if repair is not None:
        if (not alarms or repair["start"] != alarms[0]["time"] or not repair["start"] <= repair["finish"] <= arm["spent"]
                or repair["approved"] != (len(leases) == 2)
                or (repair["approved"] and (repair["finish"] <= repair["start"]
                                            or leases[-1] != (repair["finish"], repair["proposed"])))):
            raise ValueError(f"an unverified repair provided evidence on {identity}")
    elif len(leases) == 2:
        raise ValueError(f"a second lease lacked its completed audit on {identity}")
    if set(arm["scores"]) != set(PHASES):
        raise ValueError(f"the released controller was not independently assessed at both clocks on {identity}")
    for phase, clock in zip(PHASES, clocks, strict=True):
        plan = live_at(timeline, clock)
        outcome = arm["scores"][phase]
        if (outcome["active"] != (plan is not None) or not 0 <= outcome["minimum"] <= outcome["value"] <= 1.
                or (plan is None and outcome != dict(baseline, active=False))):
            raise ValueError(f"the independent score did not match the active lease on {identity}")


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
        raise ValueError("the monitor report requires every registered source shard exactly once")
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
