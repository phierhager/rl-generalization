"""Bound capture gain when the public readout conceals part of the goal."""

import argparse
from fractions import Fraction
from pathlib import Path

from confirmatory.study import write_csv
from wide_transfer.public_program_external_tasks import SloshCapture
from wide_transfer.public_rooted_role_external_tasks import ArticulatedCapture


def exact(value):
    return Fraction(str(value))


def best_setpoint(demands, slope, tolerance):
    breakpoints = {target + sign * distance for target in demands for sign in (1, -1)
                   for distance in (tolerance, tolerance + 1 / slope)}

    def grade(position):
        return sum(max(0, 1 - slope * max(0, abs(position - target) - tolerance)) for target in demands) / len(demands)

    value, point = max((grade(position), position) for position in breakpoints)
    return value, point


def group_value(demands, key, slope, tolerance):
    groups = {}
    for target in demands:
        groups.setdefault(key(target), []).append(target)
    total = 0
    for possible in groups.values():
        value, _ = best_setpoint(possible, slope, tolerance)
        total += value * len(possible)
    return total / len(demands)


def report():
    settings = (
        ('articulated_reverse_capture', ArticulatedCapture.DEMANDS, '3.8', '.092', '.993'),
        ('nonlinear_slosh_capture', SloshCapture.TARGETS, '3.5', '.079', '.9935'),
    )
    for family, goals, slope, tolerance, mean_grade in settings:
        goals = tuple(map(exact, goals))
        scope = exact('.95') * exact(mean_grade)
        partitions = (
            ('full', lambda demand: demand), ('sign', lambda demand: demand > 0),
            ('magnitude', abs), ('absent', lambda _: None),
        )
        for name, key in partitions:
            retained = group_value(goals, key, exact(slope), exact(tolerance))
            cap = scope * retained
            row = dict(family=family, report=name, retained=float(retained), attainable_upper=float(cap),
                       largest_hidden_share_for_80=None, largest_hidden_share_for_90=None)
            for target in (80, 90):
                bound = (1 - Fraction(target, 100) / scope) / (1 - retained) if retained < 1 else 1
                row[f'largest_hidden_share_for_{target}'] = float(min(1, max(0, bound)))
            yield row


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output', type=Path, required=True)
    args = parser.parse_args()
    write_csv(args.output, list(report()))
