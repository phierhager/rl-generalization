"""Compute control ceilings when current queries drop the relevant precursor evidence."""

import argparse
from fractions import Fraction
from math import comb
from pathlib import Path

from confirmatory.study import write_csv
from wide_transfer.adaptive_history_external_tasks import PairAssembly
from wide_transfer.guarded_transfer import OPERATIONAL


def matching_partitions(labels):
    if not labels:
        yield ()
        return
    first,*rest = labels
    for second in rest:
        remaining = tuple(label for label in rest if label!=second)
        for tail in matching_partitions(remaining):
            yield ((first,second),*tail)


def complete_pair_gain(available):
    """Grant the better tie orientation in all pairs that receive both commands."""
    p = Fraction(9,16)
    return sum(Fraction(correct,4)*comb(available,correct)*p**correct*(1-p)**(available-correct)
               for correct in range(3,available+1))


def assembly_bounds():
    items = PairAssembly.items
    matchings = tuple(matching_partitions(tuple(range(items))))
    for left in range(items+1):
        best = Fraction()
        for matching in matchings:
            compatible = sum(first<left<=second for first,second in matching)
            best += complete_pair_gain(compatible)
        value = best/len(matchings)
        yield dict(family='irreversible_pair_assembly',retained='request order without previews',
                   left_assignments=left,raw_gain_upper=float(value),offered_gain_upper=float(value)*OPERATIONAL)
    value = complete_pair_gain(items//2)
    yield dict(family='irreversible_pair_assembly',retained='whole matching without item values',
               left_assignments=items//2,raw_gain_upper=float(value),offered_gain_upper=float(value)*OPERATIONAL)


def checksum_bound():
    # Every retained batch has at least two independent fair bits. The running
    # parity is an invertible transform of the independent batch parities.
    raw = sum(Fraction(correct*comb(8,correct),8*2**8) for correct in (7,8))
    return dict(family='edited_signal_checksum',retained='event timing without data bits',
                raw_gain_upper=float(raw),offered_gain_upper=float(raw)*OPERATIONAL)


if __name__=='__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output',type=Path,required=True)
    path=parser.parse_args().output
    rows = [checksum_bound(),*assembly_bounds()]
    write_csv(path,rows)
    for row in rows:
        print(row['family'],row['retained'],row.get('left_assignments'),row['offered_gain_upper'])
