"""Reassess operational assignment on the signed role-blind streaming traces."""

import argparse
from itertools import product
from pathlib import Path
from statistics import mean

from confirmatory.study import write_csv
from wide_transfer import stream_bank_panel as design
from wide_transfer.constant_role_frontier import largest_role, operational_harm, survival
from wide_transfer.monitored_stage_counts import verified_shard
from wide_transfer.reset_role_evaluation import paired_lower
from wide_transfer.stream_bank_study import matrix, validate
from wide_transfer.stream_bank_transfer import ARMS
from wide_transfer.triggered_audit_transfer import PHASES


def groups(source):
    seal = design.lock()
    prescribed = {f"{job['family']}-{job['shard']}.jsonl.gz": job for job in matrix(design)["include"]}
    paths = sorted(source.rglob("*.jsonl.gz"))
    if len(paths) != len(prescribed) or set(prescribed) != {path.name for path in paths}:
        raise ValueError("require every signed qualification payload exactly once")
    collected = {}
    for path in paths:
        family, shard = (prescribed[path.name][key] for key in ("family", "shard"))
        expected = set(product((family,), design.regimes(family), design.DRAWS[shard::design.SHARDS[family]]))
        _, rows = verified_shard(path, seal)
        for row in rows:
            identity = row["family"], row["regime"], row["draw"]
            if identity not in expected:
                raise ValueError(f"unexpected or repeated draw {identity}")
            expected.remove(identity)
            validate(design.PANEL, row, identity)
            if design.FAMILIES[family].qualified:
                collected.setdefault(identity[:2], []).append(row)
        if expected:
            raise ValueError(f"the original shard {path.name} is incomplete")
    return collected


def report(source, output):
    collected = groups(source)
    cells, leases, role = len(collected) * len(PHASES) * len(ARMS), 2, .95
    harm_tail = .025 / (2 * leases * cells)
    gain_tail = .025 / (3 * cells)
    result = []
    for (family, regime), rows in sorted(collected.items()):
        rows.sort(key=lambda row: row["draw"])
        baseline = [row["baseline"]["value"] for row in rows]
        feasible = [row["witness"] - b for row, b in zip(rows, baseline, strict=True)]
        for (index, phase), arm in product(enumerate(PHASES), ARMS):
            records = [row["arms"][arm] for row in rows]
            counts = [sum(event["cause"] == "raw_loss" and event["time"] <= row["clocks"][index]
                          for event in rec["alarms"]) for row, rec in zip(rows, records, strict=True)]
            bounds = survival(counts, leases, harm_tail)
            upper = operational_harm(role, bounds.upper)
            gains = [role * (rec["scores"][phase]["value"] - b) for rec, b in zip(records, baseline, strict=True)]
            headroom = paired_lower(feasible, gain_tail)
            cell = dict(family=family, regime=regime, phase=phase, arm=arm, draws=len(rows),
                        raw_loss_draws=sum(map(bool, counts)), second_loss_draws=sum(count == 2 for count in counts),
                        at_95_harm_lower=operational_harm(role, bounds.lower), at_95_harm_upper=upper,
                        supported_assignment=largest_role(.05, bounds.upper),
                        assignment_not_ruled_out=largest_role(.05, bounds.lower),
                        at_95_point_gain=mean(gains), at_95_gain_lower=paired_lower(gains, gain_tail),
                        at_95_fraction_of_witness=mean(gains) / mean(feasible) if mean(feasible) > 0 else None)
            for target in (80, 90):
                margin = paired_lower([d - target / 100 * (1. - b) for d, b in zip(gains, baseline, strict=True)], gain_tail)
                cell[f"at_95_oracle_{target}_lower_margin"] = margin
                cell[f"at_95_oracle_{target}_and_operational_harm"] = headroom > 0 and margin >= 0 and upper <= .05
            result.append(cell)
    output.parent.mkdir(parents=True, exist_ok=True)
    write_csv(output, result)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    report(**vars(parser.parse_args()))
