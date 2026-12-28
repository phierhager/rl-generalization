"""Attribute repaired-lease gains and harm to the frozen screening decisions."""

import argparse
import json
from collections import Counter
from itertools import product
from pathlib import Path
from statistics import mean

from confirmatory.study import write_csv
from wide_transfer import repair_stress_panel as design
from wide_transfer.guarded_evaluation import ALIAS
from wide_transfer.monitored_stage_counts import verified_shard
from wide_transfer.repair_stress_study import matrix, validate
from wide_transfer.repair_stress_transfer import ARMS
from wide_transfer.triggered_audit_transfer import PHASES


def groups(source):
    seal = design.lock()
    scheduled = {f"{job['family']}-{job['shard']}.jsonl.gz": job for job in matrix(design)["include"]}
    paths = sorted(source.rglob("*.jsonl.gz"))
    if len(paths) != len(scheduled) or set(scheduled) != {path.name for path in paths}:
        raise ValueError("require each original protected challenge shard once")
    collected = {}
    for path in paths:
        family, shard = (scheduled[path.name][key] for key in ("family", "shard"))
        _, rows = verified_shard(path, seal)
        expected = set(product((family,), design.regimes(family), design.DRAWS[shard::design.SHARDS[family]]))
        for row in rows:
            identity = row["family"], row["regime"], row["draw"]
            if identity not in expected:
                raise ValueError(f"unexpected or repeated qualification draw {identity}")
            expected.remove(identity)
            validate(design.PANEL, row, identity)
            if design.FAMILIES[family].qualified:
                collected.setdefault(identity[:2], []).append(row)
        if expected:
            raise ValueError(f"missing original records from {path.name}")
    return collected


def summarize(rows, phase, arm):
    index = PHASES.index(phase)
    stages, policies = Counter(), {}
    offered = []
    for row in rows:
        clock, record = row["clocks"][index], row["arms"][arm]
        offered.append(record["scores"][phase]["offered_value"] - row["baseline"]["value"])
        repair = record["repair"]
        if repair is None or repair["finish"] > clock:
            continue
        stages["completed_repairs"] += 1
        screening = repair["screen"]
        stages["viable_nominees"] += screening["viable"]
        stages["screen_vetoes"] += screening["viable"] - screening["passed"]
        stages["repair_declined"] += repair["candidate"] is None
        if repair["approved"]:
            stages["recertified"] += 1
            altered = repair["primary"] != repair["candidate"]
            stages["changed_primary"] += altered
            key = json.dumps(repair["candidate"], separators=(",", ":"))
            mode = policies.setdefault(key, Counter())
            mode["released"] += 1
            mode["changed_primary"] += altered
            mode["operational_episodes"] += sum(repair["finish"] < time <= clock for time in record["live_times"])
            mode["operational_losses"] += sum(repair["finish"] < time <= clock for time in record["live_losses"])
            mode["raw_losses"] += sum(repair["finish"] < time <= clock for time in record["raw_losses"])
    fields = ("completed_repairs", "viable_nominees", "screen_vetoes", "repair_declined", "recertified", "changed_primary")
    return dict(**{key: stages[key] for key in fields}, offered_gain=mean(offered)), policies


def report(source, output, policy_output):
    cells, policy_rows = [], []
    for (family, regime), rows in sorted(groups(source).items()):
        rows.sort(key=lambda row: row["draw"])
        equality = sum(row["arms"][ARMS[0]] == row["arms"][ARMS[1]] for row in rows)
        if regime == ALIAS and equality != len(rows):
            raise ValueError(f"the challenge placebo changed the ordinary path in {family}")
        for phase, arm in product(PHASES, ARMS):
            cell, policies = summarize(rows, phase, arm)
            common = dict(family=family, regime=regime, phase=phase, arm=arm)
            cells.append(dict(**common, draws=len(rows), identical_paths=equality, **cell))
            policy_rows.extend(dict(**common, plan=plan, **counts) for plan, counts in sorted(policies.items()))
    output.parent.mkdir(parents=True, exist_ok=True)
    policy_output.parent.mkdir(parents=True, exist_ok=True)
    write_csv(output, cells)
    write_csv(policy_output, policy_rows)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--policy-output", type=Path, required=True)
    report(**vars(parser.parse_args()))
