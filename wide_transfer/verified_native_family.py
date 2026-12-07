"""Verify a complete native family while its panel's other families are still running."""

import argparse
from pathlib import Path

from confirmatory.study import file_hash, read_json, write_csv, write_json
from online_study.__main__ import read_records
from wide_transfer import archived_study
from wide_transfer.continual_evaluation import CHANGE_WINDOW, RECOVERY, TOTAL
from wide_transfer.live_response_mechanisms import describe, stage_cell, verified_witness
from wide_transfer.monitored_stage_counts import PANELS, checkpoint_changes, stage_counts, stage_flags


REGISTRY = {**PANELS, "archive_controls": (archived_study, range(archived_study.DRAW_BASE,
                                                               archived_study.DRAW_BASE + archived_study.DRAWS))}


def witness_draws(suite, study):
    if suite == "live_response":
        from wide_transfer.live_response_witness import DRAWS

        return DRAWS
    if suite == "certified_feedback":
        from wide_transfer.certified_feedback_witness import DRAWS

        return DRAWS
    if suite == "knapsack_available":
        return study.WITNESS
    return study.WITNESS_DRAWS


def report(suite, family, source, witness, output):
    study, draws = REGISTRY[suite]
    seal = study.lock()
    spec = study.FAMILIES[family]
    if (spec.qualified and witness is None) or (suite == "archive_controls" and spec.qualified):
        raise ValueError("this family needs a registered independent native comparison")
    modes = study.regimes(family)
    expected = {(mode, draw) for mode in modes for draw in draws}
    groups = {mode: [] for mode in modes}
    shifts = {mode: [] for mode in modes}
    conditional = {mode: [] for mode in modes}
    receipts, seen = [], set()
    for path in sorted(source.rglob("*.jsonl.gz")):
        records = list(read_records(path))
        receipt = dict(sha256=file_hash(path), lock=seal, rows=len(records))
        if read_json(path.with_suffix(".json")) != receipt:
            raise ValueError(f"source receipt failed for {path.name}")
        receipts.append(dict(family=family, file=path.name, **receipt))
        for row in records:
            mode, draw = identity = row["regime"], row["draw"]
            learner = row["learner"]
            upper = study.PANEL.oracle_upper(family, mode, draw) if spec.qualified else None
            if (row["family"] != family or identity not in expected or identity in seen or learner["spent"] != TOTAL
                or learner["blocked"] or not CHANGE_WINDOW[0] <= row["switch"] <= CHANGE_WINDOW[1]
                or row["cutoff"] != row["switch"] + RECOVERY or row.get("oracle_upper") != upper
                or (row["comparator"] is not None) != spec.qualified
                or (row.get("return_control") is not None) != (spec.qualified and mode == "actions")):
                raise ValueError(f"invalid or unexpected registered draw {identity}")
            if spec.qualified:
                shifts[mode].append(describe(row))
                conditional[mode].append(stage_flags(row, spec.baseline))
            row.pop("learner")
            groups[mode].append(row)
            seen.add(identity)
    if seen != expected:
        raise ValueError(f"incomplete {family} source, missing {len(expected - seen)} registered trials")

    cells = [study.PANEL.aggregate(family, mode, sorted(group, key=lambda row: row["draw"])) for mode, group in groups.items()]
    tables = {"cells.csv": cells, "source-receipts.csv": receipts}
    if spec.qualified:
        floors = {(family, mode): spec.baseline for mode in modes}
        native = verified_witness(witness, floors, witness_draws(suite, study))
        tables["transfer-stages.csv"] = [stage_cell(family, mode, shifts[mode], native[family, mode],
                                                     spec.baseline, study.PANEL.qualified) for mode in modes]
        stages, gains = stage_counts(suite, family, conditional)
        tables["conditional-stages.csv"] = stages
        tables["availability-and-gain.csv"] = gains
        tables["checkpoint-changes.csv"] = list(checkpoint_changes(suite, family, conditional, spec.baseline))
        outcome = dict(cells=len(cells), registered_draws=len(seen), harm_passes=sum(row["risk_pass"] for row in cells),
                       joint_80=sum(row["risk_pass"] and row["oracle_80_pass"] for row in cells),
                       joint_90=sum(row["risk_pass"] and row["oracle_90_pass"] for row in cells))
    else:
        outcome = dict(cells=len(cells), registered_draws=len(seen), control_passes=sum(row["control_pass"] for row in cells))
    output.mkdir(parents=True, exist_ok=True)
    for name, rows in tables.items():
        write_csv(output / name, rows)
    write_json(output / "family-summary.json", outcome)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--panel", choices=REGISTRY, required=True)
    parser.add_argument("--family", required=True)
    parser.add_argument("--input", type=Path, required=True)
    parser.add_argument("--witness", type=Path)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    report(args.panel, args.family, args.input, args.witness, args.output)
