"""Attribute high-assignment results using the original paired records."""

import argparse
from collections import Counter
from itertools import product
import json
from pathlib import Path
from statistics import mean, median

from confirmatory.study import write_csv
from wide_transfer import guarded_panel as design
from wide_transfer.guarded_study import matrix, validate
from wide_transfer.guarded_transfer import ARMS, OPERATIONAL
from wide_transfer.monitored_stage_counts import verified_shard
from wide_transfer.reset_role_evaluation import paired_lower
from wide_transfer.triggered_audit_transfer import PHASES


def groups(source):
    seal = design.lock()
    prescribed = {f"{job['family']}-{job['shard']}.jsonl.gz": job for job in matrix(design)["include"]}
    paths = sorted(source.rglob("*.jsonl.gz"))
    if len(paths) != len(prescribed) or {path.name for path in paths} != set(prescribed):
        raise ValueError("require the complete guarded qualification")
    collected = {}
    for path in paths:
        family, shard = (prescribed[path.name][key] for key in ("family", "shard"))
        receipt, rows = verified_shard(path, seal)
        expected = set(product((family,), design.regimes(family), design.DRAWS[shard::design.SHARDS[family]]))
        for row in rows:
            identity = row["family"], row["regime"], row["draw"]
            if identity not in expected:
                raise ValueError(f"unexpected or duplicate outcome {identity}")
            expected.remove(identity)
            validate(design.PANEL, row, identity)
            if design.FAMILIES[family].qualified:
                collected.setdefault(identity[:2], []).append(row)
        if expected:
            raise ValueError(f"missing outcomes for {path.name} with receipt {receipt['sha256']}")
    return collected


def timing(rows, horizon, phase_index):
    blocked_at_loss = control_only = treatment_only = 0
    for row in rows:
        switch, clock = row["switch"], row["clocks"][phase_index]
        control, treatment = (row["arms"][name] for name in ARMS)
        earlier = {time for time in control["raw_losses"] if switch < time <= clock}
        later = {time for time in treatment["raw_losses"] if switch < time <= clock}
        control_only += bool(earlier) and not later
        treatment_only += bool(later) and not earlier
        blocked_at_loss += bool(earlier) and not later and any(
            changed > 0 and not harm and finish <= clock and start + (horizon - remaining) + 2 in earlier
            for start, finish, remaining, changed, harm in treatment["scope_exits"])
    return dict(raw_loss_control_only=control_only, raw_loss_treatment_only=treatment_only,
                late_withdrawal_matching_control_loss=blocked_at_loss)


def repair_episodes(rows, arm, phase_index):
    """Count actual post-repair use up to the scoring clock, with censoring at withdrawal."""
    plans = {}
    for row in rows:
        item = row["arms"][arm]
        repair, finish = item["repair"], row["clocks"][phase_index]
        if repair is None or not repair["approved"] or repair["finish"] > finish:
            continue
        start = repair["finish"]
        key = json.dumps(repair["candidate"], separators=(",", ":"))
        count = plans.setdefault(key, Counter())
        count["recertified"] += 1
        count["operational_episodes"] += sum(start < t <= finish for t in item["live_times"])
        count["operational_losses"] += sum(start < t <= finish for t in item["live_losses"])
        count["raw_losses"] += sum(start < t <= finish for t in item["raw_losses"])
    return plans


def report(source, output, repair_output):
    all_groups = groups(source)
    tail = .05 / (len(all_groups) * len(PHASES) * len(ARMS) * 4)
    cells, repair_rows = [], []
    for (family, regime), rows in sorted(all_groups.items()):
        rows.sort(key=lambda row: row["draw"])
        baseline = [row["baseline"]["value"] for row in rows]
        headroom = [row["witness"]["value"] - b for row, b in zip(rows, baseline, strict=True)]
        upper = [row["ceiling"] - b for row, b in zip(rows, baseline, strict=True)]
        for index, phase in enumerate(PHASES):
            reroutes = timing(rows, design.FAMILIES[family].horizon, index)
            for arm in ARMS:
                records = [row["arms"][arm] for row in rows]
                scores = [item["scores"][phase] for item in records]
                active = [score["active"] for score in scores]
                offered = [score["offered_value"] - b for score, b in zip(scores, baseline, strict=True)]
                repairs = [(record["repair"], row["switch"]) for row, record in zip(rows, records, strict=True)
                           if record["repair"] is not None
                           and row["switch"] <= record["repair"]["start"] <= record["repair"]["finish"] <= row["clocks"][index]]
                admitted = [repair["finish"] - switch for repair, switch in repairs if repair["approved"]]
                best_quality = [OPERATIONAL * maximum * available for maximum, available in zip(upper, active, strict=True)]
                best_availability = [gain + OPERATIONAL * maximum * (not available)
                                     for gain, maximum, available in zip(offered, upper, active, strict=True)]
                plans = repair_episodes(rows, arm, index)
                repair_rows.extend(dict(family=family, regime=regime, phase=phase, arm=arm, plan=plan, **counts)
                                   for plan, counts in sorted(plans.items()))
                after_repair_raw = sum(count["raw_losses"] for count in plans.values())
                all_raw = sum(sum(time <= row["clocks"][index] for time in rec["raw_losses"])
                              for row, rec in zip(rows, records, strict=True))
                cell = dict(family=family, regime=regime, phase=phase, arm=arm, draws=len(rows), active=sum(active),
                            offered_headroom_fraction=mean(offered) / mean(headroom) if mean(headroom) > 0 else None,
                            offered_gain_if_active=sum(offered) / sum(active) if sum(active) else None,
                            oracle_quality_gain=mean(best_quality), oracle_availability_gain=mean(best_availability),
                            median_to_recertification=median(admitted) if admitted else None,
                            after_recertified_raw_losses=after_repair_raw, initial_raw_losses=all_raw - after_repair_raw,
                            **reroutes)
                for target, gains in product((80, 90), ("quality", "availability")):
                    repaired = best_quality if gains == "quality" else best_availability
                    margins = [target / 100 * feasible - gain for feasible, gain in zip(headroom, repaired, strict=True)]
                    cell[f"shortfall_at_{target}_with_oracle_{gains}"] = paired_lower(margins, tail)
                cells.append(cell)
    output.parent.mkdir(parents=True, exist_ok=True)
    write_csv(output, cells)
    repair_output.parent.mkdir(parents=True, exist_ok=True)
    write_csv(repair_output, repair_rows)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--repair-output", type=Path, required=True)
    report(**vars(parser.parse_args()))
