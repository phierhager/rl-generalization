"""Run a sealed availability companion against exact native subset solutions."""

import argparse
import json
from pathlib import Path

import numpy as np

from confirmatory.study import file_hash, read_json, write_csv, write_json
from online_study.__main__ import compressed_records, read_records
from wide_transfer.available_feedback_evaluation import AvailableFeedbackEvaluation
from wide_transfer.continual_evaluation import CHANGE_WINDOW, RECOVERY, TOTAL
from wide_transfer.knapsack_available_panel import ITEMS, FAMILIES, KnapsackEpisodes, best_subset, objective, oracle_upper, regimes
from wide_transfer.live_response_mechanisms import describe, stage_cell, verified_witness
from wide_transfer.panel import REGIMES
from wide_transfer.transport_learner import CheckedTrials
from wide_transfer.verify import ROOT
from wide_transfer.verify_available_feedback import verify_available_feedback


QUALIFIED = "knapsack"
DRAWS, WITNESS, ENGINEERING = range(1050000, 1050256), range(1050300, 1050364), 1050400
SHARDS = {QUALIFIED: 16, "knapsack_unprotected": 8}
PANEL = AvailableFeedbackEvaluation("external-knapsack-available", FAMILIES, KnapsackEpisodes, regimes, oracle_upper)


def lock():
    verify_available_feedback()
    manifest = ROOT / "wide_transfer" / "knapsack-available-lock.json"
    for path, digest in read_json(manifest)["sources"].items():
        if file_hash(ROOT / path) != digest:
            raise ValueError(f"the sealed subset-selection source changed: {path}")
    return file_hash(manifest)


def generate(family, shard, output, smoke):
    seal = lock()
    if not 0 <= shard < SHARDS[family]:
        raise ValueError("unregistered subset-selection shard")
    draws = (ENGINEERING,) if smoke else DRAWS[shard::SHARDS[family]]
    output.mkdir(parents=True, exist_ok=True)
    path = output / f"{family}-{shard}.jsonl.gz"
    with compressed_records(path) as write:
        for draw in draws:
            for mode in regimes(family):
                write(PANEL.case(family, mode, draw))
    metadata = dict(sha256=file_hash(path), lock=seal, rows=len(draws) * len(regimes(family)))
    write_json(path.with_suffix(".json"), metadata)
    print(metadata)


def witness_trial(mode, draw):
    environment = KnapsackEpisodes(QUALIFIED, mode, 0, f"knapsack-available-witness:{draw}")
    try:
        world = CheckedTrials(environment)
        world.reset()
        task = environment.task
        values = objective(np.asarray(task.state.values, dtype=float), mode == "objective")
        subset, _ = best_subset(np.asarray(task.state.weights, dtype=float), values)
        for _ in range(ITEMS):
            legal = np.asarray(task.observation.action_mask)
            desired = np.flatnonzero(legal & subset)
            if not len(desired):
                desired = np.flatnonzero(legal)
            command = int(desired[0])
            index = (3 * (command - 1)) % ITEMS if mode == "actions" else command
            _, outcome = world.step(index)
            if outcome.done:
                break
        if not outcome.done or world.spent > ITEMS + 1 or environment.blocked:
            raise ValueError("the exhaustive witness violated its native command budget")
        return dict(family=QUALIFIED, regime=mode, draw=draw, value=outcome.reward, steps=world.spent,
                    gain=outcome.reward > world.interface.fixed_retreat)
    finally:
        environment.close()


def witness(mode, output):
    lock()
    rows = [witness_trial(mode, draw) for draw in WITNESS]
    output.mkdir(parents=True, exist_ok=True)
    write_csv(output / "draws.csv", rows)


def summarize(directory, witness_dir, output):
    seal = lock()
    modes = {(name, mode): [] for name in FAMILIES for mode in regimes(name)}
    qualified = {(QUALIFIED, mode): FAMILIES[QUALIFIED].baseline for mode in REGIMES}
    stages = {key: [] for key in qualified}
    expected = {(family, mode, draw) for family, mode in modes for draw in DRAWS}
    seen = set()
    for path in sorted(directory.rglob("*.jsonl.gz")):
        draws = list(read_records(path))
        if read_json(path.with_suffix(".json")) != dict(sha256=file_hash(path), lock=seal, rows=len(draws)):
            raise ValueError(f"invalid source receipt on {path.name}")
        for row in draws:
            family, mode, draw = identity = row["family"], row["regime"], row["draw"]
            if identity not in expected or identity in seen:
                raise ValueError(f"unexpected or duplicate held-out identity {identity}")
            learned, key = row["learner"], (family, mode)
            upper = oracle_upper(family, mode, draw) if key in qualified else None
            if (learned["blocked"] or learned["spent"] != TOTAL or row["cutoff"] != row["switch"] + RECOVERY
                or not CHANGE_WINDOW[0] <= row["switch"] <= CHANGE_WINDOW[1] or row["oracle_upper"] != upper
                or (key in qualified) != (row["comparator"] is not None)
                or (key in qualified and mode == "actions") != (row["return_control"] is not None)):
                raise ValueError(f"unregistered training budget, edit or comparison on {identity}")
            if key in qualified:
                stages[key].append(describe(row))
            row.pop("learner")
            modes[key].append(row)
            seen.add(identity)
    if seen != expected:
        raise ValueError(f"sealed companion missing {len(expected - seen)} registered draws")
    native = verified_witness(witness_dir, qualified, WITNESS)
    cells = [PANEL.aggregate(*key, sorted(part, key=lambda row: row["draw"])) for key, part in modes.items()]
    controls = [row for row in cells if not row["qualified"]]
    primary = [row for row in cells if row["qualified"]]
    summary = dict(qualifying=len(primary),
                   joint_80=sum(row["risk_pass"] and row["oracle_80_pass"] for row in primary),
                   joint_90=sum(row["risk_pass"] and row["oracle_90_pass"] for row in primary),
                   controls=len(controls), control_passes=sum(row["control_pass"] for row in controls),
                   preserved=sum(row["preserved"] for row in primary),
                   availability_lift=sum(row["availability_gain_pass"] for row in primary))
    output.mkdir(parents=True, exist_ok=True)
    write_csv(output / "cells.csv", cells)
    write_csv(output / "transfer-stages.csv", [stage_cell(*key, stages[key], native[key], floor, PANEL.qualified)
                                               for key, floor in qualified.items()])
    write_json(output / "verdict.json", summary)
    print(summary)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="command", required=True)
    commands.add_parser("matrix")
    for command in ("smoke", "generate"):
        generate_parser = commands.add_parser(command)
        generate_parser.add_argument("--family", choices=FAMILIES, required=True)
        generate_parser.add_argument("--shard", type=int, default=0)
        generate_parser.add_argument("--output", type=Path, required=True)
    compare = commands.add_parser("witness")
    compare.add_argument("--regime", choices=REGIMES, required=True)
    compare.add_argument("--output", type=Path, required=True)
    report = commands.add_parser("summarize")
    report.add_argument("--input", type=Path, required=True)
    report.add_argument("--witness", type=Path, required=True)
    report.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    if args.command == "matrix":
        lock()
        print(json.dumps(dict(include=[dict(family=family, shard=shard)
                                       for family, count in SHARDS.items() for shard in range(count)])))
    elif args.command == "summarize":
        summarize(args.input, args.witness, args.output)
    elif args.command == "witness":
        witness(args.regime, args.output)
    else:
        generate(args.family, args.shard, args.output, args.command == "smoke")


if __name__ == "__main__":
    main()
