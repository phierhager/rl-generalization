"""Verify complete families before the final panel assembly."""

import argparse
from pathlib import Path
from statistics import mean, median

from confirmatory.study import write_csv
from wide_transfer import evidence_study, typed_study
from wide_transfer.deployment_timing import durations, verified_cases
from wide_transfer.typed_reuse import ORIGINAL_LOCK


def report(module, source, families, output, digest=None):
    groups = {(family, regime): [] for family in families for regime in module.REGIMES}
    timings = {key: [] for key in groups}
    for row in verified_cases(module, source, families, digest):
        key = row["family"], row["regime"]
        timings[key].append(durations(row))
        checkpoint = "initial" if row["regime"] == "stationary" else str(module.RECOVERY)
        policy = row["assessment"][checkpoint]["policy"]
        record = row["learner"]["records"].get(policy, {})
        row["typed_feedback"] = "feedback" in record
        row["anchored_context"] = record.get("anchored", False)
        del row["learner"]
        groups[key].append(row)
    cells = []
    for key, group in groups.items():
        cell = evidence_study.summarize_cell(*key, group)
        cell["feedback_at_checkpoint"] = sum(row["typed_feedback"] for row in group)
        cell["context_at_checkpoint"] = sum(row["anchored_context"] for row in group)
        issued = [item["initial_proof"] for item in timings[key] if item["initial_proof"] is not None]
        fresh = [item["first_fresh"] for item in timings[key] if item["first_fresh"] is not None]
        cell.update(median_initial_proof=median(issued) if issued else None,
                    median_first_fresh=median(fresh) if fresh else None,
                    proof_but_no_live=sum(item["proof_but_no_live"] for item in timings[key]),
                    mean_active_fraction=mean(item["active_fraction"] for item in timings[key]))
        cells.append(cell)
    write_csv(output, cells)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--evidence", type=Path, required=True)
    parser.add_argument("--typed", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    args.output.mkdir(parents=True, exist_ok=True)
    report(evidence_study, args.evidence, ("tictactoe", "memory_chain"), args.output / "evidence-families.csv")
    report(typed_study, args.typed, ("pendulum",), args.output / "typed-families.csv", ORIGINAL_LOCK)
