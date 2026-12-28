"""Calculate which public evidence is sufficient for the disclosed parity decision."""

import argparse
from collections import defaultdict
from fractions import Fraction
from itertools import combinations, product
from pathlib import Path

from confirmatory.study import write_csv
from wide_transfer.joint_reply_transfer_external_tasks import DelayedCalibratedParity as task


SOURCES = 'left_report', 'middle_report', 'coded_parity_report'
CALIBRATIONS = (0, 1)


def outcomes(mask, alternate):
    bins = defaultdict(lambda: [[0, 0, 0], [0, 0, 0]])
    for left, middle, right, calibration in product((0, 1), repeat=4):
        sensed = left, middle, left ^ middle ^ right
        readout = tuple(sensed[i] for i in mask)
        expected = task.appropriate(left, middle, right, calibration, alternate)
        bins[readout][calibration][expected] += 1
    return tuple(tuple(counts) for _, counts in sorted(bins.items()))


def utility(p):
    return Fraction(4, 5) * p + Fraction(1, 5) * p ** task.rounds


def stationary_values(mask, alternate):
    bins = outcomes(mask, alternate)
    visible = tuple(Fraction(sum(max(counts[c]) for counts in bins), 8) for c in CALIBRATIONS)
    persistent, redrawn = 0, 0
    for table in product(range(3), repeat=len(bins)):
        rates = tuple(Fraction(sum(counts[c][command] for counts, command in zip(bins, table, strict=True)), 8)
                      for c in CALIBRATIONS)
        persistent = max(persistent, sum(map(utility, rates))/2)
        redrawn = max(redrawn, utility(sum(rates)/2))
    return sum(map(utility, visible))/2, persistent, redrawn


def report():
    masks = tuple(mask for width in range(4) for mask in combinations(range(3), width))
    for alternate, mask in product((False, True), masks):
        visible, hidden_static, hidden_fresh = stationary_values(mask, alternate)
        yield dict(objective='edited' if alternate else 'original', public_reports='+'.join(SOURCES[i] for i in mask),
                   reports=len(mask), visible_calibration=float(visible), hidden_persistent_calibration=float(hidden_static),
                   hidden_redrawn_calibration=float(hidden_fresh))


if __name__ == '__main__':
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument('--output', type=Path, required=True)
    args = cli.parse_args()
    assert stationary_values((0, 1, 2), False) == stationary_values((1, 2), False)
    assert stationary_values((1, 2), False) == (Fraction(1), Fraction(1, 2), Fraction(13, 32))
    write_csv(args.output, list(report()))
