"""Trace independently assessed comparative losses and subsequent withdrawals."""

import argparse
from itertools import product
from pathlib import Path
from statistics import mean, median

from confirmatory.study import write_csv
from wide_transfer import relative_monitor_panel as design
from wide_transfer.monitored_composition_evaluation import live_at
from wide_transfer.monitored_composition_transfer import LIVE_PROBABILITY
from wide_transfer.monitored_stage_counts import verified_shard
from wide_transfer.relative_monitor_evaluation import EARLY_DELAY
from wide_transfer.relative_monitor_study import matrix, validate
from wide_transfer.relative_monitor_transfer import ARMS
from wide_transfer.triggered_audit_transfer import PHASES


def groups(source):
    seal = design.lock()
    jobs = {f"{job['family']}-{job['shard']}.jsonl.gz": job for job in matrix(design)["include"]}
    paths = list(source.rglob("*.jsonl.gz"))
    if len(paths) != len(jobs) or {path.name for path in paths} != set(jobs):
        raise ValueError("relative loss attribution requires the entire original roster")
    result = {}
    for path in sorted(paths):
        job = jobs[path.name]
        family, shard = job["family"], job["shard"]
        remaining = set(product((family,), design.regimes(family), design.DRAWS[shard::design.SHARDS[family]]))
        _, rows = verified_shard(path, seal)
        for row in rows:
            identity = row["family"], row["regime"], row["draw"]
            if identity not in remaining:
                raise ValueError(f"unexpected or duplicate outcome {identity}")
            remaining.remove(identity)
            validate(design.PANEL, row, identity)
            if design.FAMILIES[family].qualified:
                result.setdefault(identity[:2], []).append(row)
        if remaining:
            raise ValueError(f"incomplete qualification shard {path.name}")
    return result


def report(source, output):
    results = []
    for (family, regime), rows in sorted(groups(source).items()):
        for arm in ARMS:
            for index, phase in enumerate(PHASES):
                alarms = []
                reversals = []
                available = []
                withdrawals = []
                repairs = []
                paired_gain = []
                for row in rows:
                    item = row["arms"][arm]
                    cutoff = row["clocks"][index]
                    first = next((event for event in item["alarms"] if row["switch"] <= event["time"] <= cutoff), None)
                    margin = item["scores"][phase]["value"] - row["baseline"]["value"]
                    available.append(margin)
                    if first is not None:
                        alarms.append(first)
                    if row["nonfalling_reversal"]:
                        reversals.append(row)
                        paired_gain.append(margin)
                        if first is not None:
                            withdrawals.append(first["time"] - row["switch"])
                            repair = item["repair"]
                            if repair is not None and repair["start"] >= first["time"] and repair["finish"] <= cutoff:
                                repairs.append(repair["approved"])
                incumbent_prior = mean(row["incumbent_prior"] for row in reversals) if reversals else None
                incumbent_edit = mean(row["incumbent_current"] for row in reversals) if reversals else None
                reference = mean(row["baseline"]["value"] for row in reversals) if reversals else None
                results.append(dict(family=family, regime=regime, arm=arm, phase=phase, draws=len(rows),
                                    active_at_edit=sum(live_at(row["arms"][arm]["timeline"], row["switch"] - 1) is not None
                                                       for row in rows),
                                    absolute_alarms=sum(event["cause"] == "return" for event in alarms),
                                    raw_alarms=sum(event["cause"] == "raw_loss" for event in alarms),
                                    comparative_alarms=sum(event["cause"] == "relative" for event in alarms),
                                    nonfalling_reversals=len(reversals), prompt_reversal_alarms=sum(delay <= EARLY_DELAY for delay in withdrawals),
                                    median_reversal_alarm_delay=median(withdrawals) if withdrawals else None,
                                    repair_attempts_after_reversal=len(repairs), successful_repairs_after_reversal=sum(repairs),
                                    incumbent_before_reversal=incumbent_prior, incumbent_after_reversal=incumbent_edit,
                                    reference_in_reversal=reference, gain_on_reversal_draws=mean(paired_gain) if paired_gain else None,
                                    available_gain_over_reference=mean(available),
                                    offered_gain_over_reference=LIVE_PROBABILITY * mean(available)))
    output.parent.mkdir(parents=True, exist_ok=True)
    write_csv(output, results)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    report(**vars(parser.parse_args()))
