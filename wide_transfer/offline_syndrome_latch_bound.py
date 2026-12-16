"""Quantify the long-horizon value of observing an actuator-dependent state."""

import argparse
from collections import defaultdict
from fractions import Fraction
from functools import cache
from itertools import product
from pathlib import Path

from confirmatory.study import write_csv


MODEL_STATES = tuple(product((0, 1), repeat=2))
MAPS = tuple(product((0, 1), repeat=2))


def without_memory(horizon):
    """Maximize gain over time-dependent maps of the exact current parity."""
    @cache
    def optimum(remaining, counts):
        if not remaining:
            return sum(count * (horizon - misses) for count, (_, misses) in zip(counts, MODEL_STATES, strict=True))
        values = []
        for commands in MAPS:
            updated = defaultdict(int)
            for count, (latch, misses) in zip(counts, MODEL_STATES, strict=True):
                for parity, command in enumerate(commands):
                    errors = misses + (command != (parity ^ latch))
                    if errors < 2:
                        updated[latch ^ command, errors] += count
            values.append(optimum(remaining - 1, tuple(updated[state] for state in MODEL_STATES)))
        return max(values)

    return Fraction(optimum(horizon, (1, 0, 0, 0)), horizon * 2**horizon)


def with_execution_error(horizon, reading_error, command_error, observed):
    """Use parity of physical commands or the parity of requested commands."""
    distribution = {(0, 0): Fraction(1)}
    for _ in range(horizon):
        updated = defaultdict(Fraction)
        for (offset, misses), weight in distribution.items():
            for measured, delivered in product((0, 1), repeat=2):
                probability = (reading_error if measured else 1 - reading_error) * (command_error if delivered else 1 - command_error)
                drift = offset ^ delivered
                errors = misses + (measured ^ drift)
                if errors < 2:
                    updated[0 if observed else drift, errors] += weight * probability
        distribution = updated
    return sum(weight * Fraction(horizon - misses, horizon) for (_, misses), weight in distribution.items())


def rows():
    bit_error = Fraction(3, 2000)
    parity_error = (1 - (1 - 2 * bit_error)**3)/2
    ceiling = without_memory(9)
    for horizon in (9,18,36):
        for command_error in (Fraction(0), Fraction(1,200), Fraction(1,100), Fraction(1,20)):
            tracked = with_execution_error(horizon, parity_error, command_error, True)
            carried = with_execution_error(horizon, parity_error, command_error, False)
            independent_error = parity_error + command_error - 2 * parity_error * command_error
            closed_form = (1 - independent_error)**(horizon - 1)*(1+(horizon - 2)*independent_error)
            if tracked != closed_form or command_error == 0 and tracked != carried:
                raise ValueError('agree with the independent mistake calculation under authenticated execution')
            yield dict(horizon=horizon, parity_report_error=float(parity_error), command_error=float(command_error),
                       executed_history_gain=float(tracked), requested_history_gain=float(carried),
                       without_history_exact=str(ceiling) if horizon == 9 else None,
                       without_history_gain=float(ceiling) if horizon == 9 else None)


if __name__ == '__main__':
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument('--output', type=Path, required=True)
    args = cli.parse_args()
    write_csv(args.output, list(rows()))
