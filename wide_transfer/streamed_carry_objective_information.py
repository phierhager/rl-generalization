"""Exact evidence for two opposite objectives in disclosed streamed carry."""

import argparse
from fractions import Fraction
from math import ceil, log, log1p
from pathlib import Path

from confirmatory.study import write_csv
from wide_transfer.public_segment_count_external_tasks import StreamingCarry
from wide_transfer.streamed_carry_memory_bound import INPUTS, PREDICTIONS


MEAN_CREDIT = Fraction(397, 400)


def local_logger(places):
    """Integer completion counts for both objectives at each possible carry."""
    frontier = [(1, 1, 1, 1)]
    for _ in range(places):
        candidates = set()
        for remaining in frontier:
            for prediction in PREDICTIONS:
                counts = [0, 0, 0, 0]
                for carry in (0, 1):
                    for digits, guess in zip(INPUTS, prediction, strict=True):
                        following, target = divmod(digits + carry, 2)
                        goal = 2 * (guess != target)
                        counts[goal + carry] += remaining[goal + following]
                candidates.add(tuple(counts))
        frontier = []
        for point in sorted(candidates, reverse=True):
            if not any(all(old >= current for old, current in zip(other, point, strict=True)) for other in frontier):
                frontier.append(point)
    return Fraction(max(ordinary + flipped for ordinary, _, flipped, _ in frontier), len(INPUTS) ** places)


def divergences(places, write_gap):
    stay_on_writes = (1 + Fraction(-1, 3) ** write_gap) / 2
    return {
        'reference': Fraction(0),
        'uniform_commands': 2 * Fraction(1, 4) ** places,
        'nonrepeating_commands': Fraction(1, 2) ** places * stay_on_writes ** (places - 1),
        'uniform_write_commands': 2 * Fraction(1, 2) ** places,
        'best_local_digits': local_logger(places),
        'whole_arithmetic_probe': Fraction(1),
    }


def gain(divergence, logs):
    return MEAN_CREDIT * (1 - (1 - divergence) ** logs / 2)


def required_logs(divergence, target):
    if target <= MEAN_CREDIT / 2:
        return 0
    if divergence == 0 or target > MEAN_CREDIT or target == MEAN_CREDIT and divergence < 1:
        return None
    if divergence == 1:
        return 1
    return ceil(log(float(2 * (1 - target / MEAN_CREDIT))) / log1p(-float(divergence)))


def rows():
    for horizon in (4, 8, StreamingCarry.places):
        for logger, divergence in divergences(horizon, StreamingCarry.period).items():
            yield dict(places=horizon, logger=logger, one_log_tv_exact=str(divergence), one_log_tv=float(divergence),
                       mean_credit=float(MEAN_CREDIT), worst_gain_at_48=float(gain(divergence, 48)),
                       logs_needed_for_80=required_logs(divergence, Fraction(4, 5)),
                       logs_needed_for_90=required_logs(divergence, Fraction(9, 10)))


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output', type=Path, required=True)
    write_csv(parser.parse_args().output, list(rows()))
