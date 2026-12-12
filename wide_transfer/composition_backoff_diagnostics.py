"""Track stress detection, recovery and independent audit failures."""

import argparse
from collections import defaultdict
from pathlib import Path
from statistics import mean

from confirmatory.study import write_csv
from wide_transfer import composition_backoff_panel as design
from wide_transfer.composition_backoff_study import matrix, validate
from wide_transfer.composition_backoff_transfer import ARMS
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
        control = [row["arms"][ARMS[0]] for row in rows]
        observed_risk = [arm["candidate"]["minimum"] < floor for arm in control]
        for phase in PHASES:
            for name in ARMS:
                arms = [row["arms"][name] for row in rows]
                gates = [(arm, arm["gates"][phase]) for arm in arms if phase in arm["gates"]]
                approved = [arm for arm, gate in gates if gate["approved"]]
                results.append(dict(
                    family=family, regime=regime, phase=phase, arm=name, draws=len(rows), audited=len(gates),
                    stress_runs=sum(bool(arm["stress_returns"]) for arm in arms),
                    stress_episodes=sum(len(arm["stress_returns"]) for arm in arms),
                    backoff=sum(arm["backoff"] for arm in arms), recovered=sum(arm["backoff"] for arm in approved),
                    original_composition_risky=sum(observed_risk),
                    detected_risky_composition=sum(risk and arm["backoff"] for risk, arm in zip(observed_risk, arms, strict=True)),
                    gain_pass=sum(gate["lower_gain"] >= MIN_GAIN for _, gate in gates),
                    risk_pass=sum(max(gate["harm_upper"], gate["conditional_harm_upper"]) <= RISK for _, gate in gates),
                    approved=len(approved), raw_candidate_loss_draws=sum(arm["candidate"]["minimum"] < floor for arm in arms),
                    raw_released_loss_draws=sum(arm["candidate"]["minimum"] < floor for arm in approved),
                    minimum_audit_count=min((gate["audit_episodes"] for _, gate in gates), default=None),
                ))
    output.parent.mkdir(parents=True, exist_ok=True)
    write_csv(output, results)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    report(**vars(parser.parse_args()))
