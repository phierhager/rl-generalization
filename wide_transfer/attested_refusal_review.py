"""Audit the preregistered no-command rule for the sealed Nim refusal controls."""

import argparse
from pathlib import Path

from confirmatory.study import write_csv
from wide_transfer.checked_command_study import PANEL, QUALIFICATION_DRAWS, lock, regimes
from wide_transfer.continual_evaluation import CHANGE_WINDOW, RECOVERY, TOTAL
from wide_transfer.monitored_stage_counts import verified_shard


FAMILY = "nim_unprotected"


def registered_pass(cell):
    return cell["task_commands"] == 0 and max(cell["harm_upper"], cell["paid_harm_upper"]) <= .05


def report(source, output):
    seal = lock()
    modes = regimes(FAMILY)
    expected = {(mode, draw) for mode in modes for draw in QUALIFICATION_DRAWS}
    groups = {mode: [] for mode in modes}
    seen = set()
    for path in sorted(source.rglob(f"{FAMILY}-*.jsonl.gz")):
        _, stream = verified_shard(path, seal)
        for row in stream:
            learned = row["learner"]
            mode, draw = key = row["regime"], row["draw"]
            if (row["family"] != FAMILY or key not in expected or key in seen or learned["spent"] != TOTAL
                    or learned["blocked"] or not CHANGE_WINDOW[0] <= row["switch"] <= CHANGE_WINDOW[1]
                    or row["cutoff"] != row["switch"] + RECOVERY or row["comparator"] is not None
                    or row["mechanism"]["paid"] != learned["paid"]):
                raise ValueError(f"invalid sealed refusal draw {key}")
            seen.add(key)
            groups[mode].append(row)
    if seen != expected:
        raise ValueError(f"the refusal audit is missing {len(expected - seen)} registered trials")

    cells = []
    for mode, rows in groups.items():
        cell = PANEL.aggregate(FAMILY, mode, sorted(rows, key=lambda row: row["draw"]))
        cells.append(dict(cell, registered_no_command_pass=registered_pass(cell)))
    output.mkdir(parents=True, exist_ok=True)
    write_csv(output / "refusal-review.csv", cells)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input", dest="source", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    report(**vars(parser.parse_args()))
