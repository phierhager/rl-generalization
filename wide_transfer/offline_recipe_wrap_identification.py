"""Compute how often protected scouts identify a wrapped action displacement."""

import argparse
from collections import Counter
from fractions import Fraction
from itertools import product
from pathlib import Path

from confirmatory.study import write_csv
from wide_transfer.live_action_memory_external_tasks import DEPTHS, DepthEngraving
from wide_transfer.offline_engraving_terminal_scarcity import multinomial


EVIDENCE = (3, 12, 48)


def evidence_per_surface():
    return evidence_in_lot(4, 13, DEPTHS, DepthEngraving.modulus, DepthEngraving.scale, DepthEngraving.offset)


def evidence_in_lot(strokes, radix, effects, modulus, scale, offset):
    shifts = (0, *(scale * (radix**2 * first + radix * second + third) for first, second, third in effects))
    counts = Counter()
    for recipe in product(range(strokes + 1), repeat=3):
        if sum(recipe) != strokes:
            continue
        origin = (scale * (radix**5 + recipe[0] * radix**4 + recipe[1] * radix**3) + offset) % modulus
        mass = multinomial(recipe)
        for commands in product(range(len(shifts)), repeat=strokes - 1):
            reading, observed = origin, 0
            for command in commands:
                shifted = reading + shifts[command]
                if command:
                    observed |= 1 << (2 * (command - 1) + (shifted >= modulus))
                reading = shifted % modulus
            counts[observed] += mass
    return counts


def coverage(outcomes, surfaces_per_episode, episodes):
    total = sum(outcomes.values())
    unresolved = Counter({0: 1})
    for surfaces in range(1, surfaces_per_episode * episodes + 1):
        following = Counter()
        for before, count in unresolved.items():
            for observed, mass in outcomes.items():
                combined = before | observed
                if all(combined & pair != pair for pair in EVIDENCE):
                    following[combined] += count * mass
        unresolved = following
        identified = 1 - Fraction(sum(unresolved.values()), total**surfaces)
        if surfaces % surfaces_per_episode == 0:
            yield dict(episodes=surfaces // surfaces_per_episode, surfaces=surfaces,
                       wrap_identification=float(identified), exact_wrap_identification=str(identified))


def calculate():
    return coverage(evidence_per_surface(), DepthEngraving.surfaces, 8)


if __name__ == '__main__':
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument('--output', type=Path, required=True)
    options = cli.parse_args()
    write_csv(options.output, list(calculate()))
