"""Replay held-out proof and lease histories to measure interaction efficiency."""

import argparse
from pathlib import Path
from statistics import mean, median

from confirmatory.study import file_hash, read_json, write_csv
from online_study.__main__ import read_records
from wide_transfer.evidence_budget import BUDGET
from wide_transfer.study import ticket_at


def verified_cases(module, directory, families=None, digest=None):
    digest = module.lock() if digest is None else digest
    families = module.FAMILIES if families is None else families
    registered = {(family, regime, draw) for family in families for regime in module.REGIMES
                  for draw in range(module.DRAW_BASE, module.DRAW_BASE + module.DRAWS)}
    seen = set()
    for path in sorted(directory.rglob("*.jsonl.gz")):
        rows = list(read_records(path))
        if read_json(path.with_suffix(".json")) != dict(sha256=file_hash(path), lock=digest, rows=len(rows)):
            raise ValueError(f"unverified shard: {path.name}")
        for row in rows:
            identity = row["family"], row["regime"], row["draw"]
            if identity in seen:
                raise ValueError(f"duplicate registered draw: {identity}")
            if row["learner"]["spent"] != row["cutoff"] + BUDGET.lease or row["learner"]["blocked"]:
                raise ValueError(f"invalid interaction account: {identity}")
            seen.add(identity)
            yield row
    if seen != registered:
        raise ValueError(f"incomplete timing input: {len(registered - seen)} missing, "
                         f"{len(seen - registered)} unexpected")


def durations(row):
    learner = row["learner"]
    switch, checkpoint = row["switch"], row["cutoff"]
    certificates = [cycle for cycle in learner["cycles"] if cycle["finish"] <= checkpoint and cycle["proof"]["bound"] > 0]
    fresh = [cycle for cycle in certificates if "bank" in cycle and cycle["start"] >= switch]
    initial = next((cycle["finish"] for cycle in certificates
                    if cycle["start"] == 0 and learner["initial"] is not None), None)
    if initial is not None and initial > BUDGET.initial:
        raise ValueError("the initial proof missed the registered horizon")
    deployment = sum(max(0, min(ticket["end"], checkpoint) - max(ticket["start"], switch))
                     for ticket in learner["tickets"])
    live = ticket_at(learner["tickets"], checkpoint)
    return dict(family=row["family"], regime=row["regime"], draw=row["draw"], initial_proof=initial,
                ever_fresh=bool(fresh), first_fresh=fresh[0]["finish"] - switch if fresh else None,
                live_at_recovery=live is not None, proof_but_no_live=bool(fresh and live is None),
                active_fraction=deployment / (checkpoint - switch))


def summarize(module, directory, output):
    rows = [durations(row) for row in verified_cases(module, directory)]
    cells = []
    for family in module.FAMILIES:
        for regime in module.REGIMES:
            cohort = [row for row in rows if row["family"] == family and row["regime"] == regime]
            issued = [row["initial_proof"] for row in cohort if row["initial_proof"] is not None]
            fresh = [row["first_fresh"] for row in cohort if row["first_fresh"] is not None]
            cells.append(dict(family=family, regime=regime, draws=len(cohort), initial_proofs=len(issued),
                              median_initial_proof=median(issued) if issued else None,
                              fresh=len(fresh), median_first_fresh=median(fresh) if fresh else None,
                              live_at_recovery=sum(row["live_at_recovery"] for row in cohort),
                              proof_but_no_live=sum(row["proof_but_no_live"] for row in cohort),
                              mean_active_fraction=mean(row["active_fraction"] for row in cohort)))
    output.mkdir(parents=True, exist_ok=True)
    write_csv(output / "timing.csv", cells)


if __name__ == "__main__":
    from wide_transfer import evidence_study, typed_study

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--cycle", choices=(2, 3), type=int, required=True)
    parser.add_argument("--input", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    summarize(evidence_study if args.cycle == 2 else typed_study, args.input, args.output)
