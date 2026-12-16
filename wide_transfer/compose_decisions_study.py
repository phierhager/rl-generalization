"""Run a frozen single-versus-composed feedback comparison."""

import argparse
from importlib import import_module
from itertools import product
import json
from math import isclose
from pathlib import Path
from random import Random

from confirmatory.study import file_hash, write_csv, write_json
from online_study.__main__ import compressed_records
from wide_transfer.compose_decisions_evaluation import verdict
from wide_transfer.compose_decisions_transfer import ARMS
from wide_transfer.monitored_stage_counts import verified_shard
from wide_transfer.triggered_audit_evaluation import CHANGE_WINDOW
from wide_transfer.triggered_audit_study import matrix
from wide_transfer.triggered_audit_transfer import CLOCK, FIT_BUDGET, MIN_GAIN, PHASES, RISK


def validate(panel, row, identity):
    family, regime, draw = identity
    seed = f"{panel.namespace}:{family}:{draw}"
    switch = Random(f"change:{seed}").randint(*CHANGE_WINDOW)
    arms = row["arms"]
    if (row["family"], row["regime"], row["draw"]) != identity or row["switch"] != switch or set(arms) != set(ARMS):
        raise ValueError(f"invalid identity or edit clock on {identity}")
    spec = panel.families[family]
    if not spec.qualified:
        if any(arm != dict(refused=True, spent=0) for arm in arms.values()):
            raise ValueError(f"a control without protection charged interactions on {identity}")
        return
    if not (spec.baseline <= row["baseline"]["minimum"] <= row["baseline"]["value"] <= 1.
            and spec.baseline <= row["witness"] <= 1.):
        raise ValueError(f"the reference or witness failed its payoff contract on {identity}")
    single, composed = (arms[arm] for arm in ARMS)
    fields = ("withdrawal", "audit_start", "scouting_episodes")
    if any(single[key] != composed[key] for key in fields):
        raise ValueError(f"the compared arms did not share their scouting budget on {identity}")
    plan = composed["template"]
    if ((single["template"] is None) != (plan is None)
            or (plan is not None and (len(single["template"]) != 1 or single["template"][0] not in plan))):
        raise ValueError(f"the composition failed to retain its single-decision component on {identity}")
    if single["template"] == plan and single != composed:
        raise ValueError(f"matching policies must reproduce the same evidence on {identity}")
    parts, residual = row["component_values"], row["composition_residual"]
    baseline = row["baseline"]["value"]
    if plan is None:
        if parts or residual is not None:
            raise ValueError(f"an absent composition cannot have constituent assessments on {identity}")
    elif (len(parts) != len(plan) or any(not 0 <= value <= 1 for value in parts)
          or not isclose(residual, composed["candidate"]["value"] - baseline - sum(value - baseline for value in parts),
                         abs_tol=1e-12)):
        raise ValueError(f"the assessed composition residual was inconsistent on {identity}")
    sampled = Random(f"audit-checkpoint:{seed}").randrange(*CLOCK)
    horizon = spec.horizon - 1
    for arm in arms.values():
        start, gates, program = arm["withdrawal"], arm["gates"], arm["template"]
        if (arm["refused"] or not 0 <= arm["spent"] <= 28672 or not switch <= start <= switch + spec.horizon + 1
                or not 0 <= arm["audit_start"] - start <= FIT_BUDGET
                or not 0 <= arm["candidate"]["minimum"] <= arm["candidate"]["value"] <= 1.
                or not 0 <= arm["candidate"]["commands_changed"] <= len(program or ())):
            raise ValueError(f"an arm exceeded the registered interaction, payout, or intervention budget on {identity}")
        if program is None:
            if gates or arm["candidate"] != row["baseline"]:
                raise ValueError(f"an absent proposal used a nonreference policy on {identity}")
            continue
        times = [age for age, _, _ in program]
        if (times != sorted(set(times)) or any(age not in (0, horizon // 4, horizon // 2) for age in times)
                or any(default is not None or not table or len(dict(table)) != len(table)
                       or any(type(action) is not int for _, action in table) for _, default, table in program)):
            raise ValueError(f"the program exceeded the fitted public decisions on {identity}")
        if set(gates) != set(PHASES) or not arm["audit_start"] < gates["sampled"]["time"] < gates["final"]["time"] == start + arm["spent"]:
            raise ValueError(f"the audit clocks disagreed with the registered budgets on {identity}")
        for phase, count in zip(PHASES, (sampled, CLOCK[1]), strict=True):
            gate = gates[phase]
            if (not 0 <= gate["disagreement"] <= count or not -1 <= gate["lower_gain"] <= 1
                    or any(not 0 <= gate[key] <= 1 for key in ("harm_upper", "conditional_harm_upper", "displacement_lower"))):
                raise ValueError(f"invalid exposure, gain or harm evidence on {identity}")
            if gate["approved"] and (gate["lower_gain"] < MIN_GAIN or max(gate["harm_upper"], gate["conditional_harm_upper"]) > RISK):
                raise ValueError(f"a composed policy was infeasibly released on {identity}")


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
