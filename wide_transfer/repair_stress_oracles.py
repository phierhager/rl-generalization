"""Evaluate supplementary payoff ceilings derived from the sealed task mechanics."""

import argparse
from csv import DictReader
from pathlib import Path
from statistics import mean

from confirmatory.study import write_csv
from wide_transfer.guarded_evaluation import ALIAS
from wide_transfer.repair_stress_stages import groups
from wide_transfer.repair_stress_transfer import ARMS
from wide_transfer.reset_role_evaluation import paired_lower
from wide_transfer.triggered_audit_transfer import PHASES


DYNAMICS_CEILINGS = {
    "checkers": .285 + .0025 * 9 + .012 * 2 + .308 + .326,
    "carriage_slosh": .284 + .05 * .31 + .324 + .326,
    "clock_synchrony": .285 + .032 + .318 + .326,
}


def report(source, registered_cells, output):
    """Keep registered harm gates and compare gains against justified smaller ceilings."""
    collected = {key: rows for key, rows in groups(source).items() if key[1] in ("dynamics", ALIAS)}
    with registered_cells.open(newline="") as stream:
        official = {(item["family"], item["regime"], item["phase"], item["arm"]): item for item in DictReader(stream)}
    tail = .01 / (len(collected) * len(PHASES) * len(ARMS) * 2)
    results = []
    for (family, law), rows in sorted(collected.items()):
        bound = DYNAMICS_CEILINGS[family]
        rows.sort(key=lambda item: item["draw"])
        baseline = [row["baseline"]["value"] for row in rows]
        for phase in PHASES:
            for arm in ARMS:
                assessed = [row["arms"][arm]["scores"][phase] for row in rows]
                if any(max(row["witness"]["value"], b, score["guarded"]["value"]) > bound + 1e-12
                       for row, b, score in zip(rows, baseline, assessed, strict=True)):
                    raise ValueError(f"an original payout exceeded its mechanical upper bound on {family}/{law}")
                gains = [score["offered_value"] - b for score, b in zip(assessed, baseline, strict=True)]
                registered = official[family, law, phase, arm]
                risk_pass = registered["risk_pass"] == "True"
                headroom = float(registered["feasible_lower"])
                entry = dict(family=family, regime=law, phase=phase, arm=arm, draws=len(rows), registered_harm_pass=risk_pass,
                             maximum_payout=bound, offered_gain=mean(gains), witness=mean(row["witness"]["value"] for row in rows),
                             mean_oracle_headroom_upper=bound - mean(baseline), witness_gain_lower=headroom)
                for target in (80, 90):
                    margin = paired_lower([gain - (target / 100) * (bound - b) for gain, b in zip(gains, baseline, strict=True)], tail)
                    entry[f"gain_{target}_lower_margin"] = margin
                    entry[f"joint_{target}"] = headroom > 0. and margin >= 0. and risk_pass
                results.append(entry)
    output.parent.mkdir(parents=True, exist_ok=True)
    write_csv(output, results)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source", type=Path, required=True)
    parser.add_argument("--registered-cells", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    report(**vars(parser.parse_args()))
