"""Trace whether frozen feedback proposals reach an independently assessed release."""

import argparse
from pathlib import Path

from confirmatory.study import write_csv
from wide_transfer.certified_feedback_panel import FAMILIES, regimes
from wide_transfer.certified_feedback_study import DRAW_BASE, DRAWS, lock
from wide_transfer.certified_feedback_witness import DRAWS as NATIVE_DRAWS
from wide_transfer.live_response_mechanisms import stage_cell, verified_draws, verified_witness


QUALIFIED = tuple(family for family, spec in FAMILIES.items() if spec.qualified)
CELLS = sum(len(regimes(family)) for family in QUALIFIED)


def report(directory, witness, output, families):
    floors = {(family, mode): FAMILIES[family].baseline for family in families for mode in regimes(family)}
    primary = verified_draws(directory, floors, range(DRAW_BASE, DRAW_BASE + DRAWS), lock())
    comparison = verified_witness(witness, floors, NATIVE_DRAWS)
    reports = []
    for (family, mode), floor in floors.items():
        key = family, mode
        rows = primary[key]
        result = stage_cell(family, mode, rows, comparison[key], floor, CELLS)
        for label in ("raw_offered", "raw_live", "marker_offered", "marker_live"):
            result[label] = sum(row[label] for row in rows)
        reports.append(result)
    output.mkdir(parents=True, exist_ok=True)
    write_csv(output / "feedback-transfer-stages.csv", reports)
    print(f"Verified {len(reports)} complete stage and native-feasibility comparisons.")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input", type=Path, required=True)
    parser.add_argument("--witness", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--family", choices=QUALIFIED)
    args = parser.parse_args()
    report(args.input, args.witness, args.output, (args.family,) if args.family else QUALIFIED)
