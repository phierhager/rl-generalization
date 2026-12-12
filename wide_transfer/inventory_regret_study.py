"""Check whether decision-relevant ambiguity accounts for the native oracle gap."""

import argparse
from pathlib import Path
from statistics import mean

from scipy.stats import beta

from confirmatory.study import write_csv
from wide_transfer.inventory_belief_witness import continuation_scores, score
from wide_transfer.inventory_study import lock


MODES = ("stationary", "observation", "time_only")
DRAWS = range(998300, 998556)


def study(mode, output):
    lock()
    transitions, values, optimum = continuation_scores()
    rows = [score(mode, "public_belief", draw, transitions, values, measure_regret=True) for draw in DRAWS]
    output.mkdir(parents=True, exist_ok=True)
    write_csv(output / "draws.csv", rows)
    n = len(rows)
    successes = sum(row["returned"] == 1 for row in rows)
    tail = 0.05 / (2 * len(MODES))
    low = float(beta.ppf(tail, successes, n - successes + 1)) if successes else 0.0
    high = float(beta.ppf(1 - tail, successes + 1, n - successes)) if successes < n else 1.0
    oracle_probability = float(optimum)
    regret = mean(row["directional_regret"] for row in rows)
    write_csv(output / "inventory-regret.csv", [dict(mode=mode, draws=n, oracle_probability=oracle_probability,
              successes=successes, realized_success_probability=successes / n, measured_oracle_gap=oracle_probability - successes / n,
              gap_lower=max(0.0, oracle_probability - high), gap_upper=max(0.0, oracle_probability - low),
              mean_directional_regret=regret, directional_prediction=oracle_probability - regret,
              ambiguous_decisions=mean(row["ambiguous_decisions"] for row in rows),
              optimal_action_conflicts=mean(row["optimal_action_conflicts"] for row in rows))])


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--mode", choices=MODES, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    study(args.mode, args.output)
