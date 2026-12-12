"""Locate candidate-selection and certification failures in the completed comparison."""

import argparse
from collections import defaultdict
from pathlib import Path
from statistics import mean

from confirmatory.study import write_csv
from wide_transfer import hazard_screen_panel as design
from wide_transfer.hazard_screen_study import matrix, validate
from wide_transfer.hazard_screen_transfer import ARMS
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
    for (family, regime), values in sorted(original_groups(source).items()):
        control, treatment = ([row["arms"][arm] for row in values] for arm in ARMS)
        changed = [a for a, b in zip(control, treatment, strict=True) if a["template"] != b["template"]]
        for phase in PHASES:
            for arm, records in zip(ARMS, (control, treatment), strict=True):
                gains = [row["candidate"]["value"] - original["baseline"]["value"]
                         for row, original in zip(records, values, strict=True)]
                gates = [row["gates"][phase] for row in records if phase in row["gates"]]
                results.append(dict(
                    family=family, regime=regime, phase=phase, arm=arm, draws=len(values), candidates=len(gates),
                    changed_choices=len(changed), changes_with_no_control_scout_exposure=sum(row["scout_disagreements"] == 0 for row in changed),
                    changes_with_observed_control_scout_loss=sum(row["scout_raw_losses"] > 0 for row in changed),
                    scouting_loss_events=sum(row["scout_raw_losses"] for row in records),
                    candidate_mean_gain=mean(gains), candidate_raw_losses=sum(row["candidate"]["harm"] for row in records),
                    candidates_with_sampled_gain=sum(gain >= MIN_GAIN for gain in gains),
                    highest_gain_lower=max((gate["lower_gain"] for gate in gates), default=None),
                    gain_pass=sum(gate["lower_gain"] >= MIN_GAIN for gate in gates),
                    risk_pass=sum(max(gate["harm_upper"], gate["conditional_harm_upper"]) <= RISK for gate in gates),
                    approved=sum(gate["approved"] for gate in gates),
                ))
    output.parent.mkdir(parents=True, exist_ok=True)
    write_csv(output, results)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    report(**vars(parser.parse_args()))
