"""Enumerate the evidence retained across a changed observation convention."""

import argparse
from collections import defaultdict
from fractions import Fraction
from itertools import product
from pathlib import Path

from confirmatory.study import write_csv
from wide_transfer.readout_boundary_tasks import ThixotropicConditioning


ACCURACY = Fraction(str(ThixotropicConditioning.accuracy))
CREDIT = Fraction('0.992')
ASSIGNMENT = Fraction('0.95')


def views(orientation, cut, sequence):
    aligned = sum(sequence[:cut])+sum(symbol ^ orientation for symbol in sequence[cut:])
    return (sequence[-1], sum(sequence), sequence, (orientation, cut, sum(sequence)), aligned)


def calculate():
    summaries = ('latest', 'counts', 'ordered', 'counts_with_review', 'aligned_counts')
    tables = [defaultdict(lambda: [Fraction(0), Fraction(0)]) for _ in summaries]
    for material, orientation, cut in product((0, 1), (0, 1), (2, 3, 4)):
        for sequence in product((0, 1), repeat=7):
            weight = Fraction(1, 12)
            for index, observed in enumerate(sequence):
                truth = material ^ (orientation if index >= cut else 0)
                weight *= ACCURACY if observed == truth else 1-ACCURACY
            for table, value in zip(tables, views(orientation, cut, sequence), strict=True):
                table[value][material] += weight
    rows = []
    for name, table in zip(summaries, tables, strict=True):
        if sum(map(sum, table.values())) != 1:
            raise ValueError('all sensor histories must carry the full probability mass')
        correct = sum(max(outcomes) for outcomes in table.values())
        rows.append(dict(summary=name, exact_accuracy=str(correct), accuracy=float(correct),
                         offered_oracle_gain=float(correct*CREDIT*ASSIGNMENT)))
    return rows


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output', required=True, type=Path)
    write_csv(parser.parse_args().output, calculate())
