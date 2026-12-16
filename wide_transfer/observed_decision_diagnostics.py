"""Locate candidate-selection and certification failures in the completed comparison."""

import argparse
from collections import defaultdict
from pathlib import Path
from statistics import mean

from confirmatory.study import write_csv
from wide_transfer import observed_decision_panel as design
from wide_transfer.observed_decision_study import matrix, validate
from wide_transfer.observed_decision_transfer import ARMS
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
        for phase in PHASES:
            for arm in ARMS:
                records = [row["arms"][arm] for row in rows]
                gates = [record["gates"][phase] for record in records if phase in record["gates"]]
                candidates = [record["candidate"] for record in records]
                reference = [row["baseline"]["value"] for row in rows]
                gains = [record["value"] - other for record, other in zip(candidates, reference, strict=True)]
                choices = [record["template"] for record in records if record["template"] is not None]
                results.append(dict(
                    family=family, regime=regime, phase=phase, arm=arm, draws=len(rows), candidates=len(gates),
                    gain_pass=sum(gate["lower_gain"] >= MIN_GAIN for gate in gates),
                    risk_pass=sum(max(gate["harm_upper"], gate["conditional_harm_upper"]) <= RISK for gate in gates),
                    approved=sum(gate["approved"] for gate in gates),
                    candidate_mean_gain=mean(gains), candidate_exposure=mean(item["displacement"] for item in candidates),
                    candidate_raw_losses=sum(item["harm"] for item in candidates),
                    candidate_gain_optimistic_selection=mean(max(0., gain) for gain in gains),
                    assessed_reference=mean(reference), assessed_witness=mean(row["witness"] for row in rows),
                    mean_context_rules=mean(len(choice[2]) for choice in choices) if choices else 0.,
                ))
    output.parent.mkdir(parents=True, exist_ok=True)
    write_csv(output, results)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    report(**vars(parser.parse_args()))
