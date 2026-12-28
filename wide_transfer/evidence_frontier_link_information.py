"""Bound masked link control with immediate feedback and hidden channel quality."""

import argparse
from decimal import Decimal
from fractions import Fraction
from itertools import product
from pathlib import Path

import numpy as np

from confirmatory.study import write_csv
from wide_transfer import evidence_frontier_panel as design
from wide_transfer.evidence_frontier_oracle_relaxation import TASK_SEAL, delay_counts, erasure_upper
from wide_transfer.evidence_frontier_oracle_relaxation import UNIT as COMPLETE_INFORMATION_SCALE
from wide_transfer.evidence_frontier_tasks import CHARGE, LINK_HORIZON, link_quota


SCALE = 10**9
GRIDS = (16, 32, 64)


def round_up(numerator, denominator):
    return (numerator + denominator - 1) // denominator


def channel_updates(grid):
    level = np.arange(grid + 1, dtype=np.int64)
    clear = 9 * level, 91 * level
    occluded = 82 * (grid - level), 18 * (grid - level)
    weights = tuple(good + bad for good, bad in zip(clear, occluded, strict=True))
    sensed = tuple(round_up(grid * (13 * likelihood + 74 * good), 100 * likelihood)
                   for good, likelihood in zip(clear, weights, strict=True))
    idle = round_up(13 * grid + 74 * level, 100)
    return grid * 100, weights, sensed, idle


def bound(grid, *, horizon=LINK_HORIZON, charge_cap=CHARGE, quota=link_quota("observation")):
    if grid <= 0 or 3 * (grid * 100)**2 * (SCALE + 1) > int(np.iinfo(np.int64).max):
        raise ValueError("the belief grid needs a positive size and exact integer probability backups")
    denominator, weights, sensed, idle = channel_updates(grid)
    shape = (charge_cap + 1, quota[0] + 1, quota[1] + 1, grid + 1, grid + 1)
    previous = np.zeros(shape, dtype=np.int64)
    previous[:, 0, 0] = SCALE
    idle_map = np.ix_(idle, idle)
    single = (
        tuple((weights[outcome][:, None], np.ix_(sensed[outcome], idle)) for outcome in (0, 1)),
        tuple((weights[outcome][None, :], np.ix_(idle, sensed[outcome])) for outcome in (0, 1)),
    )
    redundant = tuple((bool(left or right), weights[left][:, None] * weights[right][None, :],
                       np.ix_(sensed[left], sensed[right])) for left, right in product((0, 1), repeat=2))

    for steps in range(1, horizon):
        current = np.zeros_like(previous)
        current[:, 0, 0] = SCALE
        timely, delays = delay_counts(steps, 4)
        for charge, need0, need1 in product(range(1, charge_cap + 1), range(quota[0] + 1), range(quota[1] + 1)):
            if not 0 < need0 + need1 <= min(charge, steps - 1):
                continue
            best = previous[charge, need0, need1][idle_map]
            for filled in ((need0 - 1, need1), (need0, need1 - 1)):
                if min(filled) < 0:
                    continue
                pending = previous[charge - 1, need0, need1]
                delivered = previous[charge - 1, *filled]
                for (bad_weight, bad_map), (good_weight, good_map) in single:
                    expected = delays * bad_weight * pending[bad_map]
                    expected += good_weight * ((delays - timely) * pending[good_map] + timely * delivered[good_map])
                    best = np.maximum(best, round_up(expected, denominator * delays))
                if charge >= 2:
                    pending = previous[charge - 2, need0, need1]
                    delivered = previous[charge - 2, *filled]
                    expected = np.zeros_like(best)
                    for successful, weight, mapping in redundant:
                        usable = timely if successful else 0
                        expected += weight * ((delays - usable) * pending[mapping] + usable * delivered[mapping])
                    best = np.maximum(best, round_up(expected, denominator**2 * delays))
            current[charge, need0, need1] = best
        previous = current
    values = previous[charge_cap, *quota]
    if any(np.any(np.diff(values, axis=axis) < 0) for axis in (0, 1)):
        raise ValueError("the link value must increase with the probability of clear channels")
    start = round_up(grid, 2)
    return int(values[start, start])


def study(output):
    if design.lock() != TASK_SEAL:
        raise ValueError("the link information bound requires its original task law")
    short = Fraction(bound(16, horizon=3, charge_cap=1, quota=(1, 0)), SCALE)
    if not 0 <= short - Fraction(91 + 18, 2 * 100 * 3) <= Fraction(2, SCALE):
        raise ValueError("the link information bound failed the one-send calculation")
    upper = Fraction(erasure_upper("observation"), COMPLETE_INFORMATION_SCALE)
    rows = []
    for grid in GRIDS:
        success = bound(grid)
        if not 0 <= Fraction(success, SCALE) <= upper:
            raise ValueError("the masked information bound must improve under grid refinement")
        upper = Fraction(success, SCALE)
        rows.append(dict(family="delayed_erasure_link", regime="observation", belief_intervals=grid,
                         success_upper=Decimal(success) / SCALE, oracle_upper=Decimal(SCALE + 3 * success) / (4 * SCALE)))
    output.parent.mkdir(parents=True, exist_ok=True)
    write_csv(output, rows)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", required=True, type=Path)
    study(parser.parse_args().output)
