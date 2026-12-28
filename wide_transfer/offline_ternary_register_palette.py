"""Bound terminal gain when an executed controller omits a productive command."""

import argparse
from fractions import Fraction
from functools import cache
from itertools import combinations
from pathlib import Path

from confirmatory.study import write_csv
from wide_transfer.live_action_memory_external_tasks import COMMANDS, KEEP, next_register


READINGS = Fraction(1,2), Fraction(1,4), Fraction(1,4)
LAWS = 'stationary', 'dynamics', 'objective'


def optimum(horizon, commands, law, *, probability=False):
    """Grant exact reports and latent state while permitting the specified commands."""
    available = (*commands, KEEP)

    @cache
    def value(remaining, register, mistakes):
        if mistakes>1:
            return Fraction(0)
        if remaining==0:
            return Fraction(1) if probability else Fraction(horizon-mistakes,horizon)
        total = Fraction(0)
        for reading, mass in enumerate(READINGS):
            expected = COMMANDS[(reading+register+(law=='objective'))%3]
            continuation = max(value(remaining-1, next_register(register,action,law),
                                     mistakes+(action!=expected)) for action in available)
            total += mass*continuation
        return total

    return value(horizon,0,0)


def calculate():
    for horizon in (9,18,36):
        impossible = Fraction(3,4)**horizon + horizon*Fraction(1,4)*Fraction(3,4)**(horizon-1)
        for law in LAWS:
            for commands in (*combinations(COMMANDS,2), COMMANDS):
                gain = optimum(horizon,commands,law)
                probability = optimum(horizon,commands,law,probability=True)
                if (len(commands)==3 and gain!=1) or (len(commands)==2 and probability>impossible):
                    raise ValueError('the exact optimum must respect the omitted-action ceiling')
                yield dict(horizon=horizon, law=law, commands=commands, all_commands=len(commands)==3,
                           exact_gain=str(gain), gain=float(gain), positive_probability=float(probability),
                           independent_mistake_upper=float(impossible) if len(commands)==2 else None)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output',type=Path,required=True)
    args = parser.parse_args()
    write_csv(args.output,list(calculate()))
