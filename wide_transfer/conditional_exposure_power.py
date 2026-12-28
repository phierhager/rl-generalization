"""Calculate exact power for fixed-horizon and exposure-quota harm audits."""

import argparse
from itertools import product
from pathlib import Path

import numpy as np
from scipy.stats import binom

from confirmatory.study import write_csv


TARGET, TAIL = .05, .00005


def acceptance_counts(exposed, target=TARGET, tail=TAIL):
    """Largest loss count with a one-sided binomial upper no larger than target."""
    boundary = binom.ppf(tail, exposed, target).astype(int)
    return boundary - (binom.cdf(boundary, exposed, target) > tail)


def compare(draws, exposure, risk):
    sizes = np.arange(draws + 1)
    maximum_losses = acceptance_counts(sizes)
    conditional_power = binom.cdf(maximum_losses, sizes, risk)
    assignment_probabilities = binom.pmf(sizes, draws, exposure)
    fixed_power = float(assignment_probabilities @ conditional_power)
    quota_power = binom.sf(sizes - 1, draws, exposure) * conditional_power
    quota = int(np.argmax(quota_power))
    expected_draws = float(binom.cdf(quota - 1, np.arange(draws), exposure).sum())
    return dict(draw_cap=draws, exposure_rate=exposure, true_conditional_harm=risk,
                fixed_sample_power=fixed_power, best_quota=quota, quota_power=float(quota_power[quota]),
                expected_quota_draws=expected_draws, quota_loss_limit=int(maximum_losses[quota]))


def fixtures():
    for draws, exposure, risk in product((512, 1024, 1536, 2048), (.2, .35, .7), (.002, .01, .025)):
        yield compare(draws, exposure, risk)


if __name__ == '__main__':
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument('--output', type=Path, required=True)
    args = cli.parse_args()
    write_csv(args.output, list(fixtures()))
