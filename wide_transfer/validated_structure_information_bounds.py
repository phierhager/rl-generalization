"""Quantify the timing information required by the held-out examples."""

import argparse
from fractions import Fraction
from math import comb, log
from pathlib import Path

from confirmatory.study import write_csv
from wide_transfer.validated_structure_external_tasks import LATENCY, LatencyInference


def evidence_limits():
    lots = LatencyInference.rounds
    missing_timing = sum(Fraction(correct * comb(lots, correct), lots * 2**lots)
                         for correct in (lots - 1, lots))
    commands = 4
    first = log(commands) - log(commands - 1)
    equal = Fraction(1, commands - 1)
    other = (1 - equal) / (commands - 1)
    second = equal * log(commands * equal) + (commands - 1) * other * log(commands * other)
    return [
        dict(family=LATENCY, quantity='normalized raw gain upper bound with no timing information',
             value=float(missing_timing)),
        dict(family='nonrepeating_logging', quantity='one-step command correlation in nats', value=first),
        dict(family='nonrepeating_logging', quantity='two-step command correlation in nats', value=second),
        dict(family='nonrepeating_logging',
             quantity='previous over current command prediction lift for a true two-step effect in nats',
             value=first - second),
    ]


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output', type=Path, required=True)
    write_csv(parser.parse_args().output, evidence_limits())
