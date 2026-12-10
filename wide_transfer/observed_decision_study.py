"""Run a frozen fixed-command versus public-feedback qualification."""

import argparse
from importlib import import_module
from itertools import product
import json
from pathlib import Path
from random import Random

from confirmatory.study import file_hash, write_csv, write_json
from online_study.__main__ import compressed_records
from wide_transfer.monitored_stage_counts import verified_shard
from wide_transfer.observed_decision_evaluation import verdict
from wide_transfer.observed_decision_transfer import ARMS
from wide_transfer.triggered_audit_evaluation import CHANGE_WINDOW
from wide_transfer.triggered_audit_study import matrix
from wide_transfer.triggered_audit_transfer import CLOCK, FIT_BUDGET, MIN_GAIN, PHASES, RISK


def validate(panel, row, identity):
    family, regime, draw = identity
    seed = f"{panel.namespace}:{family}:{draw}"
    switch = Random(f"change:{seed}").randint(*CHANGE_WINDOW)
    arms = row["arms"]
    if identity != (row["family"], row["regime"], row["draw"]) or row["switch"] != switch or set(arms) != set(ARMS):
        raise ValueError(f"invalid registered identity or edit clock on {identity}")
    spec = panel.families[family]
    if not spec.qualified:
        if any(arm != dict(refused=True, spent=0) for arm in arms.values()):
            raise ValueError(f"an unprotected environment entered exploration on {identity}")
        return
    if not (spec.baseline <= row["baseline"]["minimum"] <= row["baseline"]["value"] <= 1
            and spec.baseline <= row["witness"] <= 1):
        raise ValueError(f"the independent reference or witness failed its payoff contract on {identity}")
    fixed, learned = (arms[arm] for arm in ARMS)
    paired = ("withdrawal", "audit_start", "scouting_episodes", "reference_scouting_episodes")
    if any(fixed[key] != learned[key] for key in paired):
        raise ValueError(f"scouting was required to match across policies on {identity}")
    if learned["template"] is not None and (fixed["template"] is None or learned["template"][0] != fixed["template"][0]):
        raise ValueError(f"the compared interventions must use the same decision time on {identity}")
    sampled = Random(f"audit-checkpoint:{seed}").randrange(*CLOCK)
    for name, arm in arms.items():
        start, gates, template = arm["withdrawal"], arm["gates"], arm["template"]
        if (arm["refused"] or not 0 <= arm["spent"] <= 28672 or not switch <= start <= switch + spec.horizon + 1
                or not 0 <= arm["audit_start"] - start <= FIT_BUDGET
                or not 0 <= arm["reference_scouting_episodes"] <= arm["scouting_episodes"]
                or not 0 <= arm["candidate"]["minimum"] <= arm["candidate"]["value"] <= 1):
            raise ValueError(f"the candidate, reference, or costs were invalid on {identity}")
        if template is None:
            if gates or arm["candidate"] != row["baseline"]:
                raise ValueError(f"an absent candidate must use the supplied reference on {identity}")
            continue
        age, default, table = template
        horizon = spec.horizon - 1
        if (age not in (0, horizon // 4, horizon // 2)
                or (name == ARMS[0] and (type(default) is not int or table))
                or (name == ARMS[1] and (default is not None or not table or any(type(action) is not int for _, action in table)
                                        or list(dict(table)) != sorted(set(token for token, _ in table))
                                        or len(table) != len(dict(table))))):
            raise ValueError(f"a policy changed more than the registered decision on {identity}")
        if set(gates) != set(PHASES) or not arm["audit_start"] < gates["sampled"]["time"] < gates["final"]["time"] == start + arm["spent"]:
            raise ValueError(f"the independent audit clocks were invalid on {identity}")
        for phase, count in zip(PHASES, (sampled, CLOCK[1]), strict=True):
            gate = gates[phase]
            if (not 0 <= gate["disagreement"] <= count or not -1 <= gate["lower_gain"] <= 1
                    or any(not 0 <= gate[key] <= 1 for key in ("harm_upper", "conditional_harm_upper", "displacement_lower"))):
                raise ValueError(f"the registered coverage or payoff bounds were invalid on {identity}")
            if gate["approved"] and (gate["lower_gain"] < MIN_GAIN or max(gate["harm_upper"], gate["conditional_harm_upper"]) > RISK):
                raise ValueError(f"a deployment exceeded a gain or harm limit on {identity}")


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
