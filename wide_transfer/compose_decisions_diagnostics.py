"""Attribute gain, harm and residuals to observed feedback composition."""

import argparse
from collections import defaultdict
from pathlib import Path
from statistics import mean

from confirmatory.study import write_csv
from wide_transfer import compose_decisions_panel as design
from wide_transfer.compose_decisions_study import matrix, validate
from wide_transfer.compose_decisions_transfer import ARMS
from wide_transfer.monitored_stage_counts import verified_shard
from wide_transfer.triggered_audit_transfer import MIN_GAIN, PHASES, RISK


def original_groups(source):
    seal = design.lock()
    paths = list(source.rglob("*.jsonl.gz"))
    jobs = matrix(design)["include"]
    expected = {f"{job['family']}-{job['shard']}.jsonl.gz" for job in jobs}
    if len(paths) != len(expected) or {path.name for path in paths} != expected:
        raise ValueError("the diagnostic requires every original qualification shard")
    groups = defaultdict(list)
    for path in paths:
        _, rows = verified_shard(path, seal)
        family, index = path.name.removesuffix(".jsonl.gz").rsplit("-", 1)
        roster = {(family, law, draw) for law in design.regimes(family)
                  for draw in design.DRAWS[int(index)::design.SHARDS[family]]}
        for row in rows:
            identity = row["family"], row["regime"], row["draw"]
            if identity not in roster:
                raise ValueError(f"unexpected or duplicate qualification identity {identity}")
            roster.remove(identity)
            validate(design.PANEL, row, identity)
            if design.FAMILIES[family].qualified:
                groups[identity[:2]].append(row)
        if roster:
            raise ValueError(f"the original shard {path.name} is incomplete")
    return groups


def report(source, output):
    results = []
    for (family, regime), rows in sorted(original_groups(source).items()):
        floor = design.FAMILIES[family].baseline
        single = [row["arms"][ARMS[0]] for row in rows]
        composed = [row["arms"][ARMS[1]] for row in rows]
        distinct = [(row, a, b) for row, a, b in zip(rows, single, composed, strict=True) if a["template"] != b["template"]]
        residual = [row["composition_residual"] for row, _, _ in distinct]
        for phase in PHASES:
            for arm, records in zip(ARMS, (single, composed), strict=True):
                gates = [(rec, rec["gates"][phase]) for rec in records if phase in rec["gates"]]
                approved = [rec for rec, gate in gates if gate["approved"]]
                gains = [rec["candidate"]["value"] - row["baseline"]["value"] for row, rec in zip(rows, records, strict=True)]
                candidates = [rec["candidate"] for rec in records]
                results.append(dict(
                    family=family, regime=regime, phase=phase, arm=arm, draws=len(rows), candidates=len(gates),
                    composed_choices=len(distinct),
                    composition_residual=mean(residual) if residual else None,
                    negative_composition_residuals=sum(value < -1e-10 for value in residual),
                    gain_pass=sum(gate["lower_gain"] >= MIN_GAIN for _, gate in gates),
                    risk_pass=sum(max(gate["harm_upper"], gate["conditional_harm_upper"]) <= RISK for _, gate in gates),
                    approved=len(approved), candidate_mean_gain=mean(gains),
                    candidate_mean_changed_commands=mean(item["commands_changed"] for item in candidates),
                    candidate_raw_first_losses=sum(item["harm"] for item in candidates),
                    candidates_with_any_raw_loss=sum(item["minimum"] < floor for item in candidates),
                    released_with_any_raw_loss=sum(rec["candidate"]["minimum"] < floor for rec in approved),
                    released_raw_first_losses=sum(rec["candidate"]["harm"] for rec in approved),
                ))
    output.parent.mkdir(parents=True, exist_ok=True)
    write_csv(output, results)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    report(**vars(parser.parse_args()))
