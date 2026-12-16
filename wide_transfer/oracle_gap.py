"""Bound the achieved fraction of optimal gain with independent feasible controls."""

import argparse
import csv
from math import log, sqrt
from pathlib import Path

from scipy.stats import beta

from confirmatory.study import write_csv


def index(path, arm=None):
    with path.open(newline="") as handle:
        rows = [row for row in csv.DictReader(handle) if arm is None or row["arm"] == arm]
    matches = {(row["family"], row["regime"]): row for row in rows}
    if len(matches) != len(rows):
        raise ValueError(f"duplicate family and regime in {path}")
    return matches


def bound(registered, witnesses, alpha=0.05, target=0.80):
    """Use normalized bounded gains and binomial witness successes."""
    if not witnesses or not witnesses.keys() <= registered.keys() or not 0 < alpha < 1:
        raise ValueError("a nonempty matched witness panel and valid error rate are required")
    tail = alpha / (2 * len(witnesses))
    for (family, regime), witness in sorted(witnesses.items()):
        row = registered[family, regime]
        gain, n = float(row["fraction"]), int(row["draws"])
        successes, trials = int(witness["success"]), int(witness["draws"])
        if not (0 <= gain <= 1 and n > 0 and 0 <= successes <= trials and trials > 0):
            raise ValueError(f"invalid gain or trial count for {(family, regime)}")
        upper = min(1.0, gain + sqrt(-log(tail) / (2 * n)))
        lower = float(beta.ppf(tail, successes, trials - successes + 1)) if successes else 0.0
        fraction = min(1.0, upper / lower) if lower > 0 else None
        yield dict(family=family, regime=regime, learner_gain=gain, learner_gain_upper=upper,
                   witness_gain=successes / trials, witness_gain_lower=lower, oracle_fraction_upper=fraction,
                   below_target=fraction is not None and fraction < target)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--registered", type=Path, required=True)
    parser.add_argument("--witness", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    write_csv(args.output, list(bound(index(args.registered), index(args.witness))))
