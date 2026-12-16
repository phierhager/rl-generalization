"""Measure the evidence needed to approve a policy when an outcome floor can fail."""

import argparse
from pathlib import Path

import numpy as np
from scipy.stats import beta, binom

from confirmatory.study import write_csv
from wide_transfer.study import upper_binomial


BASELINE = 0.25
MARGINS = (0.001, 0.15)
PROBE_COUNTS = (1, 80, 256, 1024)
WORLDS = ("valid", "stable_breach", "after_validation")
DRAWS = 8192


def decision_limit(probes, margin, rule):
    if rule == "trust_declaration":
        return 0
    losses = np.arange(probes)
    upper = beta.ppf(0.95, losses + 1, probes - losses)
    possible = losses[(1 - upper) * (BASELINE + margin) > BASELINE]
    return int(possible[-1]) if len(possible) else -1


def study(output):
    rng = np.random.default_rng(820000)
    rows = []
    for margin in MARGINS:
        harmful_rate = 1.5 * margin / (BASELINE + margin)
        for world in WORLDS:
            observed_rate = harmful_rate if world == "stable_breach" else 0.0
            applied_rate = harmful_rate if world != "valid" else 0.0
            gain = (1 - applied_rate) * (BASELINE + margin) - BASELINE
            for probes in PROBE_COUNTS:
                failures = rng.binomial(probes, observed_rate, size=DRAWS)
                for rule in ("trust_declaration", "bound_breach_rate"):
                    limit = decision_limit(probes, margin, rule)
                    approved = int((failures <= limit).sum())
                    harmed = approved if gain < 0 else 0
                    rows.append(dict(world=world, margin=margin, probes=probes, rule=rule, draws=DRAWS, approved=approved,
                                     harm=harmed, harm_upper=upper_binomial(harmed, DRAWS, 0.05),
                                     exact_approval=float(binom.cdf(limit, probes, observed_rate)),
                                     approval_gain=gain, observed_breach_rate=observed_rate, applied_breach_rate=applied_rate))
    output.mkdir(parents=True, exist_ok=True)
    write_csv(output / "breach-stress.csv", rows)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True)
    study(parser.parse_args().output)
