"""Compare role allocation under visible and stale readings on the same raw path."""

import argparse
from pathlib import Path
from statistics import mean

from confirmatory.study import write_csv
from wide_transfer import reset_role_panel as design
from wide_transfer.monitored_stage_counts import verified_shard
from wide_transfer.predictable_roles import event_probability
from wide_transfer.reset_role_schedule import ARMS, HIGH_PROBABILITY, status
from wide_transfer.reset_role_study import matrix, validate
from wide_transfer.triggered_audit_transfer import PHASES


def paired_sources(source):
    seal = design.lock()
    paths = list(source.rglob("*.jsonl.gz"))
    names = {f"{job['family']}-{job['shard']}.jsonl.gz" for job in matrix(design)["include"]}
    if len(paths) != len(names) or {path.name for path in paths} != names:
        raise ValueError("the paired analysis requires the complete original qualification")
    pairs = {(family, draw): {} for family, spec in design.FAMILIES.items() if spec.qualified for draw in design.DRAWS}
    for path in sorted(paths):
        _, rows = verified_shard(path, seal)
        for row in rows:
            law = row["regime"]
            if law not in ("dynamics", "aliased"):
                continue
            family, draw = row["family"], row["draw"]
            pair = pairs[family, draw]
            if law in pair:
                raise ValueError(f"duplicate readout comparison on {family}, {draw}")
            validate(design.PANEL, row, (family, law, draw))
            pair[law] = row
    if any(set(pair) != {"dynamics", "aliased"} for pair in pairs.values()):
        raise ValueError("the fresh readout cohorts are not fully paired")
    return pairs


def verify_pair(visible, stale):
    for key in ("clocks", "switch", "baseline", "witness"):
        if visible[key] != stale[key]:
            raise ValueError(f"the stale reading changed {key}")
    visible_path, stale_path = (row["learned"] for row in (visible, stale))
    for key in visible_path.keys() - {"releases", "roles"}:
        if visible_path[key] != stale_path[key]:
            raise ValueError(f"the stale reading changed the raw learning path at {key}")
    for phase in PHASES:
        for arm in (ARMS[0], ARMS[2]):
            if visible["outcomes"][phase]["scores"][arm] != stale["outcomes"][phase]["scores"][arm]:
                raise ValueError("a constant schedule responded to a reading")


def report(source, output):
    pairs = paired_sources(source)
    results = []
    for family, spec in design.FAMILIES.items():
        if not spec.qualified:
            continue
        population = [pair for (name, _), pair in pairs.items() if name == family]
        for pair in population:
            verify_pair(pair["dynamics"], pair["aliased"])
        for law in ("dynamics", "aliased"):
            rows = [pair[law] for pair in population]
            for index, phase in enumerate(PHASES):
                clocks = [row["clocks"][index] for row in rows]
                available = [status(row["learned"], clock) for row, clock in zip(rows, clocks, strict=True)]
                for arm in ARMS:
                    masks = [row["learned"]["roles"][arm] for row in rows]
                    losses = [[(time, p) for time, p in mask["raw_losses"] if time <= clock]
                              for mask, clock in zip(masks, clocks, strict=True)]
                    counts = [len(loss) for loss in losses]
                    first_losses = [(row, loss[0]) for row, loss in zip(rows, losses, strict=True) if loss]
                    probabilities = [event_probability(p for _, p in loss) for loss in losses]
                    values = [row["outcomes"][phase]["scores"][arm]["value"] for row in rows]
                    shifted_baseline = mean(row["baseline"]["value"] for row in rows)
                    witness = mean(row["witness"] for row in rows)
                    gain = mean(values) - shifted_baseline
                    results.append(dict(family=family, regime=law, phase=phase, arm=arm, matched_draws=len(rows),
                                        active=sum(plan is not None for plan, _ in available),
                                        active_with_trusted_reading=sum(bool(trusted) for _, trusted in available),
                                        raw_loss_draws=sum(count > 0 for count in counts), raw_losses=sum(counts),
                                        high_assignment_at_first_loss=sum(p == HIGH_PROBABILITY for _, (_, p) in first_losses),
                                        raw_first_loss_within_one_horizon=sum(0 <= time - row["switch"] <= spec.horizon
                                                                            for row, (time, _) in first_losses),
                                        role_averaged_harm=mean(probabilities), value=mean(values), reference=shifted_baseline,
                                        witness=witness, delivered_gain=gain, fraction_of_witness_gain=gain / (witness - shifted_baseline)
                                        if witness > shifted_baseline else None))
    output.parent.mkdir(parents=True, exist_ok=True)
    write_csv(output, results)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    report(**vars(parser.parse_args()))
