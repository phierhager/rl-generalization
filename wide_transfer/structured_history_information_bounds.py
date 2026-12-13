"""Compute exact limits with one sensing channel or an unresolved response edit."""

import argparse
from fractions import Fraction
from itertools import product
from pathlib import Path

from confirmatory.study import write_csv
from wide_transfer.structured_history_external_tasks import FUSION, SensorFusion


def gain(correct, rounds):
    return Fraction(correct, rounds) if correct >= rounds - 1 else Fraction()


def fusion_bounds():
    rounds = SensorFusion.rounds
    paths = tuple(product((0, 1), repeat=rounds))
    change = Fraction(13, 50)
    weights = {}
    for path in paths:
        flips = sum(left != right for left, right in zip(path, path[1:]))
        weights[path] = change ** flips * (1 - change) ** (rounds - 1 - flips) / 2
    if sum(weights.values()) != 1:
        raise ValueError('the nuisance law must normalize across all binary paths')

    masked = max(sum(weight * gain(sum(a == b for a, b in zip(path, guess, strict=True)), rounds)
                     for path, weight in weights.items())
                 for guess in paths)
    nuisance = sum(gain(sum(path), rounds) for path in paths) / len(paths)
    paired_laws = max((gain(count, rounds) + gain(rounds - count, rounds)) / 2
                      for count in range(rounds + 1))
    return [
        dict(evidence=evidence, family=FUSION, numerator=bound.numerator,
             denominator=bound.denominator, raw_gain_upper=float(bound))
        for evidence, bound in (
            ('noiseless masked-condition channel only', masked),
            ('noiseless nuisance channel only', nuisance),
            ('both channels with two observationally equivalent laws before payout', paired_laws),
        )
    ]


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output', type=Path, required=True)
    write_csv(parser.parse_args().output, fusion_bounds())
