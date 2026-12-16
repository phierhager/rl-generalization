"""Allocate a finite number of protected checks to cover possible fault directions."""

import argparse
from fractions import Fraction
from itertools import product
from math import prod
from pathlib import Path

from confirmatory.study import write_csv
from wide_transfer.combined_external_panel import MIXED as COMBINED
from wide_transfer.recurrent_screen_panel import MIXED, PURE


def allocations(total, modes):
    if modes == 1:
        yield (total,)
    else:
        for first in range(total + 1):
            for rest in allocations(total - first, modes - 1):
                yield first, *rest


def miss_probabilities(detection, counts):
    """Bound survival under each fault from predictable conditional detection floors."""
    return tuple(prod((1 - probability) ** count for probability, count in zip(fault, counts, strict=True))
                 for fault in detection)


def allocate(detection, checks):
    """Minimize the largest conditional chance of missing a persistent fault."""
    if not detection or not detection[0] or type(checks) is not int or checks < 0:
        raise ValueError('provide at least one fault, one mode and a nonnegative integer check budget')
    width = len(detection[0])
    if any(len(row) != width or any(not 0 <= probability <= 1 for probability in row) for row in detection):
        raise ValueError('each fault requires a detection floor for every protected mode')
    best = min(allocations(checks, width), key=lambda counts: (max(miss_probabilities(detection, counts)), counts))
    return best, miss_probabilities(detection, best)


def study():
    menus = dict(combined=COMBINED, recurrent=MIXED, separated=PURE)
    classes = dict(single_stratum=((1,), (2,), (3,)), pressure_flags=((1, 3), (2, 3)))
    for (menu, modes), (faults, directions), conditional_probe_power, checks in product(
            menus.items(), classes.items(), (Fraction(1), Fraction(3, 4), Fraction(1, 2)), (3, 6, 9, 12)):
        detection = tuple(tuple(sum(Fraction(str(mode[index])) for index in direction) * conditional_probe_power
                                for mode in modes) for direction in directions)
        even = (checks // len(modes),) * len(modes)
        worst_even = max(miss_probabilities(detection, even))
        best, probabilities = allocate(detection, checks)
        yield dict(menu=menu, faults=faults, conditional_probe_power=float(conditional_probe_power), checks=checks,
                   equal_worst_miss=float(worst_even), optimal_worst_miss=float(max(probabilities)),
                   control=best[0], response=best[1], combined=best[2])


if __name__ == '__main__':
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument('--output', type=Path, required=True)
    write_csv(cli.parse_args().output, list(study()))
