"""Attribute matched probe alarms, repairs, and offered operational gain."""

import argparse
from itertools import product
from pathlib import Path
from statistics import mean

from confirmatory.study import write_csv
from wide_transfer import localized_repair_panel as design
from wide_transfer.localized_repair_study import matrix, validate
from wide_transfer.localized_repair_transfer import ARMS
from wide_transfer.monitored_composition_transfer import LIVE_PROBABILITY
from wide_transfer.monitored_stage_counts import verified_shard
from wide_transfer.triggered_audit_transfer import PHASES


def groups(source):
    seal = design.lock()
    names = {f"{job['family']}-{job['shard']}.jsonl.gz": job for job in matrix(design)["include"]}
    paths = list(source.rglob("*.jsonl.gz"))
    if len(paths) != len(names) or {path.name for path in paths} != set(names):
        raise ValueError("repair attribution requires every original shard exactly once")
    collected = {}
    for path in sorted(paths):
        job = names[path.name]
        family, shard = job["family"], job["shard"]
        remaining = set(product((family,), design.regimes(family), design.DRAWS[shard::design.SHARDS[family]]))
        _, rows = verified_shard(path, seal)
        for row in rows:
            identity = row["family"], row["regime"], row["draw"]
            if identity not in remaining:
                raise ValueError(f"unexpected or duplicated draw {identity}")
            remaining.remove(identity)
            validate(design.PANEL, row, identity)
            if design.FAMILIES[family].qualified:
                collected.setdefault(identity[:2], []).append(row)
        if remaining:
            raise ValueError(f"missing draws in {path.name}")
    return collected


def attribution(rows, phase):
    """Compare both arms on the full cohort and on matched pretreatment eligibility."""
    index = PHASES.index(phase)
    control, localized = ARMS
    at_risk, differences = [], []
    baseline = mean(row["baseline"]["value"] for row in rows)
    witness = mean(row["witness"] for row in rows)
    for row in rows:
        arms = row["arms"]
        trial, older = arms[localized], arms[control]
        difference = trial["scores"][phase]["value"] - older["scores"][phase]["value"]
        differences.append(difference)
        cutoff = row["clocks"][index]
        first = trial["alarms"][0] if trial["alarms"] else None
        if (first is not None and first["cause"] == "raw_loss" and first["decisions"] == 3
                and row["switch"] <= first["time"] <= cutoff and trial["single"] is not None):
            at_risk.append(difference)

    output = []
    for name in ARMS:
        audits, complete = [], []
        gains = []
        for row in rows:
            arm = row["arms"][name]
            gains.append(arm["scores"][phase]["value"] - row["baseline"]["value"])
            repair = arm["repair"]
            cutoff = row["clocks"][index]
            if repair is not None and row["switch"] <= repair["start"] <= cutoff:
                audits.append(repair)
                if repair["finish"] <= cutoff:
                    complete.append(repair)
        attempted = [repair for repair in complete if repair["dropped"] is not None]
        kept = [repair for repair in attempted if repair["approved"] and len(repair["proposed"]) == 2]
        offered_gain = LIVE_PROBABILITY * mean(gains)
        output.append(dict(arm=name, phase=phase, draws=len(rows), matched_raw_after_three=len(at_risk),
                           paired_gain=mean(differences) if name == localized else None,
                           paired_gain_given_matched_alarm=mean(at_risk) if name == localized and at_risk else None,
                           audits_started=len(audits), audits_complete=len(complete),
                           audits_approved=sum(repair["approved"] for repair in complete),
                           localized_stress_complete=len(attempted),
                           localized_stress_rejections=sum(len(repair["proposed"]) == 1 for repair in attempted),
                           two_decision_recertifications=len(kept),
                           reference=baseline, feasible_witness=witness, controller_gain=mean(gains),
                           offered_operational_gain=offered_gain,
                           offered_fraction_of_reference_relative_witness=offered_gain / (witness - baseline)
                           if witness > baseline else None))
    return output


def report(source, output):
    results = [dict(family=family, regime=regime, **entry)
               for (family, regime), rows in sorted(groups(source).items())
               for phase in PHASES for entry in attribution(rows, phase)]
    output.parent.mkdir(parents=True, exist_ok=True)
    write_csv(output, results)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    report(**vars(parser.parse_args()))
