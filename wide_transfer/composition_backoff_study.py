"""Run an independent composition stress-test and backoff qualification."""

import argparse
from importlib import import_module
from itertools import product
import json
from pathlib import Path
from random import Random

from confirmatory.study import file_hash, write_csv, write_json
from online_study.__main__ import compressed_records
from wide_transfer.composition_backoff_evaluation import verdict
from wide_transfer.composition_backoff_transfer import ARMS, MAX_STRESS, MIN_AUDIT_EPISODES, checkpoints
from wide_transfer.monitored_stage_counts import verified_shard
from wide_transfer.triggered_audit_evaluation import CHANGE_WINDOW
from wide_transfer.triggered_audit_study import matrix
from wide_transfer.triggered_audit_transfer import FIT_BUDGET, MIN_GAIN, PHASES, RISK


def validate(panel, row, identity):
    family, regime, draw = identity
    seed = f"{panel.namespace}:{family}:{draw}"
    switch = Random(f"change:{seed}").randint(*CHANGE_WINDOW)
    arms = row["arms"]
    if identity != (row["family"], row["regime"], row["draw"]) or row["switch"] != switch or set(arms) != set(ARMS):
        raise ValueError(f"the recorded draw or edit clock was outside the registration on {identity}")
    spec = panel.families[family]
    if not spec.qualified:
        if any(arm != dict(refused=True, spent=0) for arm in arms.values()):
            raise ValueError(f"a control with unknown protection entered exploration on {identity}")
        return
    if not (spec.baseline <= row["baseline"]["minimum"] <= row["baseline"]["value"] <= 1.
            and spec.baseline <= row["witness"] <= 1.):
        raise ValueError(f"the independently assessed reference or witness failed its payoff contract on {identity}")
    plain, screened = (arms[name] for name in ARMS)
    if any(plain[key] != screened[key] for key in ("withdrawal", "scout_end", "proposed", "single")):
        raise ValueError(f"the compared policies did not share fit evidence on {identity}")
    if not screened["stress_returns"] and plain != screened:
        raise ValueError(f"two identical audits disagreed without a stress rollout on {identity}")
    for name, arm in arms.items():
        start, fit_end = arm["withdrawal"], arm["scout_end"]
        readings, plan, gains = arm["stress_returns"], arm["template"], arm["gates"]
        if (arm["refused"] or not switch <= start <= switch + spec.horizon + 1 or not 0 <= arm["spent"] <= 28672
                or not 0 <= fit_end - start <= FIT_BUDGET or not 0 <= arm["audit_start"] - fit_end <= len(readings) * (spec.horizon + 1)
                or not 0 <= arm["candidate"]["minimum"] <= arm["candidate"]["value"] <= 1
                or not 0 <= arm["candidate"]["commands_changed"] <= len(plan or ())):
            raise ValueError(f"an arm exceeded its protected command, return, or budget range on {identity}")
        active = name == ARMS[1] and len(arm["proposed"] or ()) > 1
        if ((bool(readings) != active) or not 0 <= len(readings) <= MAX_STRESS or any(not 0 <= score <= 1 for score in readings)
                or any(score < spec.baseline for score in readings[:-1])):
            raise ValueError(f"the stress test exceeded its exposure limit or continued after a raw loss on {identity}")
        backoff = bool(readings and readings[-1] < spec.baseline)
        if ((active and not backoff and len(readings) != MAX_STRESS) or arm["backoff"] != backoff
                or plan != (arm["single"] if backoff else arm["proposed"])):
            raise ValueError(f"the selected policy disagreed with the stress-test rule on {identity}")
        if plan is None:
            if gains or arm["candidate"] != row["baseline"]:
                raise ValueError(f"an absent proposal was scored as a changed policy on {identity}")
            continue
        allowed = (0, (spec.horizon - 1) // 4, (spec.horizon - 1) // 2)
        times = [time for time, _, _ in plan]
        if times != sorted(set(times)) or any(time not in allowed for time in times):
            raise ValueError(f"a recovered policy had an unregistered intervention time on {identity}")
        if (set(gains) != set(PHASES)
                or not arm["audit_start"] < gains["sampled"]["time"] < gains["final"]["time"] == start + arm["spent"]):
            raise ValueError(f"the evidence clocks were invalid on {identity}")
        counts = checkpoints(seed, len(readings))
        for phase, count in zip(PHASES, counts, strict=True):
            gate = gains[phase]
            if (count < MIN_AUDIT_EPISODES or gate["audit_episodes"] != count or not 0 <= gate["disagreement"] <= count
                    or not -1 <= gate["lower_gain"] <= 1
                    or any(not 0 <= gate[key] <= 1 for key in ("harm_upper", "conditional_harm_upper", "displacement_lower"))):
                raise ValueError(f"a certificate used an invalid audit count or outcome bound on {identity}")
            if gate["approved"] and (gate["lower_gain"] < MIN_GAIN or max(gate["harm_upper"], gate["conditional_harm_upper"]) > RISK):
                raise ValueError(f"a repaired or unrepaired policy was released without a valid bound on {identity}")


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
