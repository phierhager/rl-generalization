"""Run and verify the sealed external evaluation of checked command values."""

import argparse
from csv import DictReader
import json
from pathlib import Path

from confirmatory.study import file_hash, write_csv, write_json
from online_study.__main__ import compressed_records
from wide_transfer.checked_command_evaluation import CheckedCommandEvaluation, assessment
from wide_transfer.checked_command_panel import FAMILIES, NativeEpisodes, enforced_floor, oracle_upper, regimes
from wide_transfer.checked_command_panel_lock import lock
from wide_transfer.checked_command_witness import WITNESS_DRAWS
from wide_transfer.continual_evaluation import CHANGE_WINDOW, RECOVERY, TOTAL
from wide_transfer.live_response_mechanisms import describe, stage_cell, verified_witness
from wide_transfer.monitored_stage_counts import checkpoint_changes, stage_counts, stage_flags, verified_shard


QUALIFICATION_DRAWS = range(1054000, 1054256)
ENGINEERING_DRAW = 1054400
SHARDS = {"procedural_lqr": 64, "seaquest": 64, "open_spiel_nim": 32, "nim_unprotected": 8}
PANEL = CheckedCommandEvaluation("external-checked-command-value", FAMILIES, NativeEpisodes, regimes, oracle_upper, enforced_floor)


def generate(family, shard, output, smoke):
    receipt = lock()
    if not 0 <= shard < SHARDS[family]:
        raise ValueError("the shard is outside the sealed qualification design")
    draws = (ENGINEERING_DRAW,) if smoke else QUALIFICATION_DRAWS[shard::SHARDS[family]]
    modes = regimes(family)
    output.mkdir(parents=True, exist_ok=True)
    path = output / f"{family}-{shard}.jsonl.gz"
    with compressed_records(path) as write:
        for draw in draws:
            for mode in modes:
                trial = PANEL.case(family, mode, draw)
                write(trial)
                if smoke:
                    print(json.dumps(dict(family=family, regime=mode, certified=trial["learner"]["initial"] is not None,
                                          paid=trial["mechanism"]["paid"])))
    write_json(path.with_suffix(".json"), dict(sha256=file_hash(path), lock=receipt, rows=len(draws) * len(modes)))


def report(source, witness, output, only):
    seal = lock()
    families = (only,) if only else tuple(FAMILIES)
    groups = {(family, mode): [] for family in families for mode in regimes(family)}
    stages = {key: [] for key in groups if FAMILIES[key[0]].qualified}
    paired = {family: {mode: [] for mode in regimes(family)} for family in families if FAMILIES[family].qualified}
    expected = {(family, mode, draw) for family, mode in groups for draw in QUALIFICATION_DRAWS}
    receipts, seen = [], set()
    for path in sorted(source.rglob("*.jsonl.gz")):
        family = path.name.rsplit("-", 1)[0]
        if family not in families:
            continue
        receipt, stream = verified_shard(path, seal)
        receipts.append(dict(family=family, file=path.name, **receipt))
        for row in stream:
            mode, draw = row["regime"], row["draw"]
            identity = row["family"], mode, draw
            learned = row["learner"]
            spec = FAMILIES[family]
            expected_oracle = oracle_upper(family, mode, draw) if spec.qualified else None
            if (identity not in expected or identity in seen or row["family"] != family
                or learned["spent"] != TOTAL or learned["blocked"] or not CHANGE_WINDOW[0] <= row["switch"] <= CHANGE_WINDOW[1]
                or row["cutoff"] != row["switch"] + RECOVERY or row["oracle_upper"] != expected_oracle
                or (row["comparator"] is not None) != spec.qualified):
                raise ValueError(f"invalid registered identity or budget {identity}")
            if spec.qualified:
                stages[family, mode].append(describe(row))
                paired[family][mode].append(stage_flags(row, spec.baseline))
            row.pop("learner")
            groups[family, mode].append(row)
            seen.add(identity)
    if seen != expected:
        raise ValueError(f"the registered qualification is missing {len(expected - seen)} draws")

    output.mkdir(parents=True, exist_ok=True)
    cells = [PANEL.aggregate(*key, sorted(rows, key=lambda row: row["draw"])) for key, rows in groups.items()]
    write_csv(output / "cells.csv", cells)
    write_csv(output / "source-receipts.csv", receipts)
    if stages:
        if witness is None:
            raise ValueError("the qualifying report requires an independent native controller")
        floors = {key: FAMILIES[key[0]].baseline for key in stages}
        native = verified_witness(witness, floors, WITNESS_DRAWS)
        write_csv(output / "transfer-stages.csv", [stage_cell(*key, stages[key], native[key], floors[key], PANEL.qualified)
                                                  for key in stages])
        conditionals, availability, changes = [], [], []
        for family, rows in paired.items():
            conditional, gain = stage_counts("checked_command", family, rows)
            conditionals.extend(conditional)
            availability.extend(gain)
            changes.extend(checkpoint_changes("checked_command", family, rows, FAMILIES[family].baseline))
        write_csv(output / "conditional-stages.csv", conditionals)
        write_csv(output / "availability-and-gain.csv", availability)
        write_csv(output / "checkpoint-changes.csv", changes)
    verdict = assessment(cells)
    write_json(output / "verdict.json", verdict)
    print(json.dumps(verdict, sort_keys=True))


def combined_verdict(source, output):
    lock()
    expected = {(family, mode) for family in FAMILIES for mode in regimes(family)}
    cells = {}
    flags = ("qualified", "risk_pass", "oracle_80_pass", "oracle_90_pass", "action_monitor_pass",
             "preserved", "control_pass", "ranking_gain_pass")
    for path in sorted(source.rglob("cells.csv")):
        with path.open(newline="") as stream:
            for row in DictReader(stream):
                key = row["family"], row["regime"]
                if key not in expected or key in cells or int(row["draws"]) != len(QUALIFICATION_DRAWS):
                    raise ValueError(f"unexpected or incomplete native result {key}")
                for flag in flags:
                    if row.get(flag):
                        if row[flag] not in ("True", "False"):
                            raise ValueError(f"invalid gate {flag} for {key}")
                        row[flag] = row[flag] == "True"
                if row["qualified"] != FAMILIES[key[0]].qualified:
                    raise ValueError(f"qualification status does not match the sealed registration for {key}")
                cells[key] = row
    if cells.keys() != expected:
        raise ValueError("the combined verdict requires every registered native condition")
    rows = [cells[family, mode] for family in FAMILIES for mode in regimes(family)]
    output.mkdir(parents=True, exist_ok=True)
    verdict = assessment(rows)
    write_csv(output / "cells.csv", rows)
    write_json(output / "verdict.json", verdict)
    print(json.dumps(verdict, sort_keys=True))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    stage = parser.add_subparsers(dest="stage", required=True)
    stage.add_parser("matrix")
    for name in ("generate", "smoke"):
        writer = stage.add_parser(name)
        writer.add_argument("--family", choices=FAMILIES, required=True)
        writer.add_argument("--shard", type=int, default=0)
        writer.add_argument("--output", type=Path, required=True)
    summary = stage.add_parser("summarize")
    summary.add_argument("--family", choices=FAMILIES)
    summary.add_argument("--input", type=Path, required=True)
    summary.add_argument("--witness", type=Path)
    summary.add_argument("--output", type=Path, required=True)
    verdict = stage.add_parser("verdict")
    verdict.add_argument("--input", type=Path, required=True)
    verdict.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    if args.stage == "matrix":
        lock()
        print(json.dumps(dict(include=[dict(family=family, shard=i) for family, n in SHARDS.items() for i in range(n)])))
    elif args.stage == "summarize":
        report(args.input, args.witness, args.output, args.family)
    elif args.stage == "verdict":
        combined_verdict(args.input, args.output)
    else:
        generate(args.family, args.shard, args.output, args.stage == "smoke")
