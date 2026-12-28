"""Attribute recovery to retained proposals, current evidence, and fresh audits."""

import argparse
from itertools import product
from pathlib import Path
from statistics import mean, median

from confirmatory.study import write_csv
from wide_transfer import bank_repair_panel as design
from wide_transfer.bank_repair_study import matrix, validate
from wide_transfer.bank_repair_transfer import ARMS
from wide_transfer.monitored_stage_counts import verified_shard
from wide_transfer.triggered_audit_transfer import PHASES


def groups(source):
    seal = design.lock()
    jobs = {f"{job['family']}-{job['shard']}.jsonl.gz": job for job in matrix(design)["include"]}
    paths = list(source.rglob("*.jsonl.gz"))
    if len(paths) != len(jobs) or {path.name for path in paths} != set(jobs):
        raise ValueError("repair attribution requires every original source shard once")
    result = {}
    for path in sorted(paths):
        job = jobs[path.name]
        family, shard = job["family"], job["shard"]
        remaining = set(product((family,), design.regimes(family), design.DRAWS[shard::design.SHARDS[family]]))
        _, rows = verified_shard(path, seal)
        for row in rows:
            identity = row["family"], row["regime"], row["draw"]
            if identity not in remaining:
                raise ValueError(f"unexpected or duplicate repair outcome {identity}")
            remaining.remove(identity)
            validate(design.PANEL, row, identity)
            if design.FAMILIES[family].qualified:
                result.setdefault(identity[:2], []).append(row)
        if remaining:
            raise ValueError(f"the original shard {path.name} is incomplete")
    return result


def attribution(rows, phase):
    phase_index = PHASES.index(phase)
    equal_alarms = []
    for row in rows:
        alarms = row["arms"][ARMS[0]]["alarms"]
        if alarms and alarms[0]["cause"] == "relative" and row["switch"] <= alarms[0]["time"] <= row["clocks"][phase_index]:
            equal_alarms.append(row)
    deltas = [row["arms"][ARMS[1]]["scores"][phase]["value"] - row["arms"][ARMS[0]]["scores"][phase]["value"]
              for row in equal_alarms]
    baseline = mean(row["baseline"]["value"] for row in rows)
    feasible = mean(row["witness"] for row in rows)
    matched_headroom = mean(row["witness"] - row["baseline"]["value"] for row in equal_alarms) if equal_alarms else None
    for arm in ARMS:
        samples = [row["arms"][arm] for row in rows]
        eligible = [row["arms"][arm] for row in equal_alarms]
        complete = [item["repair"] for item, row in zip(eligible, equal_alarms, strict=True)
                    if item["repair"] is not None and item["repair"]["finish"] <= row["clocks"][phase_index]]
        admitted = [repair for repair in complete if repair["approved"]]
        screens = [repair["selection"] for repair in complete if repair["selection"] is not None and repair["selection"]["episodes"] > 0]
        value = mean(item["scores"][phase]["value"] for item in samples)
        gain = value - baseline
        alarm_gain = mean(item["scores"][phase]["value"] - row["baseline"]["value"]
                          for item, row in zip(eligible, equal_alarms, strict=True)) if equal_alarms else None
        yield dict(phase=phase, arm=arm, draws=len(rows), comparative_alarms=len(equal_alarms),
                   repair_paths_complete=len(complete), recertifications=len(admitted),
                   fresh_audits=sum(repair["proposed"] is not None and repair["finish"] > repair["start"] for repair in complete),
                   multidecision_recertifications=sum(len(repair["proposed"]) > 1 for repair in admitted),
                   screens_complete=len(screens), mean_screen_episodes=mean(screen["episodes"] for screen in screens) if screens else None,
                   screens_with_positive_single_or_subset=sum(screen["viable"] > 0 for screen in screens),
                   screens_tested_composite=sum(screen["stage_two"] for screen in screens),
                   screens_chose_composite=sum(screen["composite"] for screen in screens),
                   median_repair_interactions=median(repair["finish"] - repair["start"] for repair in complete) if complete else None,
                   paired_gain_on_matched_alarm=mean(deltas) if arm == ARMS[1] and deltas else None,
                   feasible_gain_fraction_on_matched_alarm=alarm_gain / matched_headroom
                   if matched_headroom is not None and matched_headroom > 0 else None,
                   assessed_value=value, reference=baseline, feasible_witness=feasible, gain=gain,
                   feasible_gain_fraction=gain / (feasible - baseline) if feasible > baseline else None)


def report(source, output):
    results = [dict(family=family, regime=regime, **fields)
               for (family, regime), rows in sorted(groups(source).items()) for phase in PHASES for fields in attribution(rows, phase)]
    output.parent.mkdir(parents=True, exist_ok=True)
    write_csv(output, results)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    report(**vars(parser.parse_args()))
