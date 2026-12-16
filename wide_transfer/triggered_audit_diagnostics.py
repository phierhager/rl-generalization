"""Attribute deployment abstention in the completed first-disagreement study."""

import argparse
from collections import defaultdict
from csv import DictReader
from pathlib import Path
from statistics import mean

from confirmatory.study import write_csv
from wide_transfer import triggered_audit_panel as design
from wide_transfer.monitored_stage_counts import verified_shard
from wide_transfer.triggered_audit_study import matrix, validate
from wide_transfer.triggered_audit_transfer import ARMS, MIN_GAIN, PHASES, RISK


def original_rows(source):
    seal = design.lock()
    paths = {path.name: path for path in source.rglob("*.jsonl.gz")}
    jobs = matrix(design)["include"]
    expected = {f"{job['family']}-{job['shard']}.jsonl.gz" for job in jobs}
    if paths.keys() != expected or len(list(source.rglob("*.jsonl.gz"))) != len(expected):
        raise ValueError("the diagnostic requires the complete original qualification")
    for job in jobs:
        family, shard = job["family"], job["shard"]
        _, rows = verified_shard(paths[f"{family}-{shard}.jsonl.gz"], seal)
        roster = {(family, law, draw) for law in design.regimes(family)
                  for draw in design.DRAWS[shard::design.SHARDS[family]]}
        for row in rows:
            identity = row["family"], row["regime"], row["draw"]
            if identity not in roster:
                raise ValueError(f"unexpected or duplicate registered identity {identity}")
            roster.remove(identity)
            validate(design.PANEL, row, identity)
            if not row["refused"]:
                yield row
        if roster:
            raise ValueError(f"the original shard {family}-{shard} is incomplete")


def report(source, cells, output):
    groups = defaultdict(list)
    for row in original_rows(source):
        groups[row["family"], row["regime"]].append(row)
    with cells.open(newline="") as file:
        primary = {(row["family"], row["regime"], row["phase"], row["arm"]): row
                   for row in DictReader(file) if row["qualified"] == "True"}
    diagnostics, proposals = [], []
    for (family, regime), rows in sorted(groups.items()):
        n = len(rows)
        floor = design.FAMILIES[family].baseline
        gains = [row["candidate"]["value"] - row["baseline"]["value"] for row in rows]
        proposals.append(dict(
            family=family, regime=regime, draws=n, proposals=sum(row["template"] is not None for row in rows),
            reference=mean(row["baseline"]["value"] for row in rows), candidate=mean(row["candidate"]["value"] for row in rows),
            witness=mean(row["witness"] for row in rows), positive_sampled_candidate_gain=sum(gain >= MIN_GAIN for gain in gains),
            sample_candidate_gain=mean(gains), positive_part_sampled_candidate_gain=mean(max(gain, 0.) for gain in gains),
            exposure=mean(row["candidate"]["displacement"] for row in rows), raw_first_losses=sum(row["candidate"]["harm"] for row in rows),
            any_raw_loss_across_32_resets=sum(row["candidate"]["minimum"] < floor for row in rows),
            changed_interactions=mean(row["spent"] for row in rows),
        ))
        for phase in PHASES:
            for arm in ARMS:
                cell = primary[family, regime, phase, arm]
                available = [row["gates"].get(phase, {}).get(arm) for row in rows]
                gates = [gate for gate in available if gate is not None]
                gain = [gate["lower_gain"] >= MIN_GAIN for gate in gates]
                marginal = [gate["harm_upper"] <= RISK for gate in gates]
                conditional = [gate["conditional_harm_upper"] <= RISK for gate in gates]
                approvals = [a and b and c for a, b, c in zip(gain, marginal, conditional, strict=True)]
                if approvals != [gate["approved"] for gate in gates] or sum(approvals) != int(cell["approved"]):
                    raise ValueError(f"the diagnostic disagrees with a registered approval on {family}/{regime}/{phase}/{arm}")
                diagnostics.append(dict(
                    family=family, regime=regime, phase=phase, arm=arm, draws=n, no_proposal=n - len(gates), gain_pass=sum(gain),
                    marginal_pass=sum(marginal), conditional_pass=sum(conditional),
                    risk_pass=sum(a and b for a, b in zip(marginal, conditional, strict=True)), approved=sum(approvals),
                    exposed=int(cell["exposed"]), raw_losses=int(cell["raw_losses"]), paid_losses=sum(row["paid"] for row in rows),
                    mean_audit_disagreements=mean(row["gates"].get(phase, {}).get("disagreement", 0) for row in rows),
                    audit_lower_gain_mean=mean(gate["lower_gain"] if gate is not None else -1. for gate in available),
                    gain_over_reference=float(cell["value"]) - float(cell["reference"]),
                ))
    output.mkdir(parents=True, exist_ok=True)
    write_csv(output / "proposal-diagnostics.csv", proposals)
    write_csv(output / "gate-diagnostics.csv", diagnostics)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source", type=Path, required=True)
    parser.add_argument("--cells", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    report(**vars(parser.parse_args()))
