"""Bound active sensor-wrap evidence in the now-disclosed held-out recipe tasks."""

import argparse
from fractions import Fraction
from itertools import product
from math import ceil, log1p
from pathlib import Path

from confirmatory.study import write_csv
from wide_transfer.live_additive_recipe_external_tasks import BALANCE, FILTER, TASKS
from wide_transfer.offline_recipe_probe_excitation import active_witness, evidence, independent_outcomes, lot_readings
from wide_transfer.offline_recipe_wrap_identification import coverage


def required_resets(reach, surfaces, target):
    if reach == 0:
        return None
    if reach == 1:
        return 1
    estimate = ceil(log1p(-float(target)) / (surfaces * log1p(-float(reach))))
    miss = (1 - reach)**surfaces
    if not 1 - miss**(estimate - 1) < target <= 1 - miss**estimate:
        raise ValueError('the proposed reset lower bound must match the exact probability')
    return estimate


def limits():
    for family in (FILTER, BALANCE):
        task = TASKS[family]
        radix = task.precision
        shifts = (0, *(task.scale * (radix**2 * a + radix * b + c) for a, b, c in task.additive))
        starts = lot_readings(task.strokes, radix, task.modulus, task.scale, task.offset)
        for moves in (task.strokes - 1, task.strokes):
            programs = tuple(product(range(len(shifts)), repeat=moves))
            paths = {opening: tuple(evidence(opening, program, shifts, task.modulus) for program in programs)
                     for opening in starts}
            independent = independent_outcomes(paths, starts, range(len(programs)))
            repeats = independent_outcomes(paths, starts, (i for i, program in enumerate(programs) if len(set(program)) == 1))
            observed = {name: list(coverage(outcomes, task.surfaces, 4))[-1]['exact_wrap_identification']
                        for name, outcomes in (('independent', independent), ('coherent', repeats))}
            max_excursion = moves * max(shifts)
            reach = Fraction(sum(mass for opening, mass in starts.items() if opening + max_excursion >= task.modulus),
                             sum(starts.values()))
            ceiling = 1 - (1 - reach)**(4 * task.surfaces)
            informed = list(active_witness(starts, paths, task.surfaces, 4))[-1]
            if max(map(Fraction, observed.values())) > informed or informed > ceiling:
                raise ValueError('active probabilities must respect the reachability ceiling')
            yield dict(family=family, interior_moves=moves, observed_terminal_reading=moves == task.strokes,
                       surfaces=task.surfaces, reach_per_surface=str(reach), ceiling_four_resets=float(ceiling),
                       informed_four_resets=float(informed), independent_four_resets=float(Fraction(observed['independent'])),
                       coherent_four_resets=float(Fraction(observed['coherent'])),
                       minimum_resets_for_80pct=required_resets(reach, task.surfaces, Fraction('.8')),
                       minimum_resets_for_90pct=required_resets(reach, task.surfaces, Fraction('.9')))


if __name__ == '__main__':
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument('--output', type=Path, required=True)
    options = cli.parse_args()
    write_csv(options.output, list(limits()))
