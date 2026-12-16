"""Exact success probability of nonrepeating probes in modular reserve matching."""

import argparse
from collections import defaultdict
from fractions import Fraction
from pathlib import Path

from confirmatory.study import write_csv
from wide_transfer.source_geometry_external_tasks import ModularReserve


def delivery_probability():
    # A random drive choice accepts one of two equally likely offers.
    states = {(offset, drive, 0): Fraction(1, 4) for offset in range(2) for drive in (0, 1)}
    for lot in range(ModularReserve.lots):
        accepted = defaultdict(Fraction)
        for (offset, drive, count), probability in states.items():
            success = Fraction(drive, 2)
            accepted[offset, drive, count] += probability*(1 - success)
            accepted[offset, drive, count + 1] += probability*success
        if lot + 1 == ModularReserve.lots:
            return sum(probability for (_, _, count), probability in accepted.items() if count >= 12)

        # The next offer has an independent offset. On each intervening step,
        # a drive command is followed by a drive with probability 1/3, and the
        # other commands are followed by a drive with probability 2/3.
        states = defaultdict(Fraction)
        for (offset, drive, count), probability in accepted.items():
            for upcoming in range(2):
                gap = 5 + upcoming - offset
                drive_next = Fraction(1, 2) + (drive - Fraction(1, 2))*(-Fraction(1, 3))**gap
                states[upcoming, 1, count] += probability*drive_next/2
                states[upcoming, 0, count] += probability*(1 - drive_next)/2


def results():
    bins = ModularReserve.first_modulus * ModularReserve.second_modulus
    delivery = delivery_probability()
    rows = []
    for rule, enough in (('nonrepeating_commands', delivery), ('all_deliveries_and_blind_topups', Fraction(1))):
        paid = enough/bins
        for resets in (1, 24, 86, 95, 112, 271):
            rows.append(dict(rule=rule, resets=resets, enough_deliveries_probability=float(enough),
                             positive_episode_probability=float(paid),
                             positive_cohort_probability=float(1 - (1 - paid)**resets)))
    return rows


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output', type=Path, required=True)
    write_csv(parser.parse_args().output, results())
