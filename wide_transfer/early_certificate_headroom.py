"""Invert the live gain bound to calculate how much early availability is required."""

import argparse
from itertools import product
from pathlib import Path

from scipy.stats import binom

from confirmatory.study import write_csv
from wide_transfer.live_terminal_repair_study import EARLY
from wide_transfer.public_cue_transfer_evaluation import bounded_lower


def necessary_active(draws, previous, renewed, target):
    """Count the fewest successful timings even at the supplied gain ceilings."""
    if bounded_lower([renewed] * draws) < target:
        return None
    low, high = 0, draws
    while low < high:
        middle = (low + high) // 2
        upper = bounded_lower([renewed] * middle + [previous] * (draws - middle))
        if upper >= target:
            high = middle
        else:
            low = middle + 1
    return low


def latest_release(draws, required, chance):
    """Invert the chance of clearing the gain gate for independent uniform clocks."""
    low, high = EARLY[0], EARLY[1] + 1
    width = high - low
    while low < high:
        middle = (low + high + 1) // 2
        available = (EARLY[1] - middle + 1) / width
        if binom.sf(required - 1, draws, available) >= chance:
            low = middle
        else:
            high = middle - 1
    return low


def study():
    draws, power = 512, .90
    for prior, replacement, target in product((0., .40, .70), (.85, .90, .94, .95), (.80, .90)):
        required = necessary_active(draws, prior, replacement, target)
        yield dict(draws=draws, stale_gain_cap=prior, fresh_gain_cap=replacement, target=target,
                   required_renewals=required,
                   required_share=required / draws if required is not None else None,
                   latest_elapsed_interactions_90_power=latest_release(draws, required, power)
                   if required is not None else None)


if __name__ == '__main__':
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument('--output', type=Path, required=True)
    write_csv(cli.parse_args().output, list(study()))
