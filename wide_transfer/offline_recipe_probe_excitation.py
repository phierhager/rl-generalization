"""Compare exact sensor-wrap identification under different temporal probe designs."""

import argparse
from collections import Counter
from fractions import Fraction
from itertools import product
from pathlib import Path

from confirmatory.study import write_csv
from wide_transfer.live_action_memory_external_tasks import DEPTHS, DepthEngraving
from wide_transfer.offline_engraving_terminal_scarcity import multinomial
from wide_transfer.offline_recipe_wrap_identification import EVIDENCE, coverage


def lot_readings(strokes, radix, modulus, scale, offset):
    starts = Counter()
    for counts in product(range(strokes + 1), repeat=3):
        if sum(counts) == strokes:
            first, second, _ = counts
            opening = (scale * (radix**5 + first * radix**4 + second * radix**3) + offset) % modulus
            starts[opening] += multinomial(counts)
    return starts


def evidence(opening, commands, shifts, modulus):
    observed, reading = 0, opening
    for command in commands:
        shifted = reading + shifts[command]
        if command:
            observed |= 1 << (2 * (command - 1) + (shifted >= modulus))
        reading = shifted % modulus
    return observed


def independent_outcomes(by_opening, starts, positions):
    counts = Counter()
    positions = tuple(positions)
    for opening, outcomes in by_opening.items():
        multiplicities = Counter(outcomes[position] for position in positions)
        counts.update({mask: starts[opening] * count for mask, count in multiplicities.items()})
    return counts


def active_witness(starts, by_opening, surfaces, episodes):
    """Optimize witness discovery given the physical effects and the opening reading."""
    mask_count = 1 << (2 * len(EVIDENCE))
    witnessed = [any(mask & pair == pair for pair in EVIDENCE) for mask in range(mask_count)]
    options = {opening: set(outcomes) for opening, outcomes in by_opening.items()}
    possibilities = [(starts[opening], tuple(masks)) for opening, masks in options.items()]
    values = list(map(int, witnessed))
    volume = sum(starts.values())
    for remaining in range(1, surfaces * episodes + 1):
        values = [sum(mass * max(values[state | seen] for seen in choices) for mass, choices in possibilities)
                  for state in range(mask_count)]
        if remaining % surfaces == 0:
            yield Fraction(values[0], volume**remaining)


def compare():
    task, strokes, radix = DepthEngraving, 4, 13
    commands = tuple(range(len(DEPTHS) + 1))
    shifts = (0, *(task.scale * (radix**2 * first + radix * second + third) for first, second, third in DEPTHS))
    programs = tuple(product(commands, repeat=strokes - 1))
    burst_positions = tuple(i for i, program in enumerate(programs) if len(set(program)) == 1)
    for shift_quarters in range(4):
        offset = task.offset + shift_quarters * (task.modulus // 4)
        starts = lot_readings(strokes, radix, task.modulus, task.scale, offset)
        paths = {opening: tuple(evidence(opening, program, shifts, task.modulus) for program in programs)
                 for opening in starts}
        constant = independent_outcomes(paths, starts, burst_positions)
        independent = independent_outcomes(paths, starts, range(len(programs)))
        mixed = independent + Counter({mask: count * (len(programs) // len(burst_positions))
                                       for mask, count in constant.items()})
        oracle = active_witness(starts, paths, task.surfaces, 4)
        maximum = (strokes - 1) * max(shifts)
        reach = Fraction(sum(mass for opening, mass in starts.items() if opening + maximum >= task.modulus),
                         sum(starts.values()))
        arms = tuple(coverage(outcomes, task.surfaces, 4) for outcomes in (independent, constant, mixed))
        for random, burst, blend, best in zip(*arms, oracle, strict=True):
            exact = tuple(Fraction(result['exact_wrap_identification']) for result in (random, burst, blend))
            ceiling = 1 - (1 - reach)**random['surfaces']
            if best < max(exact) or best > ceiling:
                raise ValueError('the informed probe must respect the randomized and reachability bounds')
            yield dict(sensor_translation_quarters=shift_quarters, episodes=random['episodes'],
                       openings_with_reachable_wrap=float(reach), independent=float(exact[0]), coherent=float(exact[1]),
                       mixed=float(exact[2]), informed=float(best), independent_exact=str(exact[0]),
                       coherent_exact=str(exact[1]), mixed_exact=str(exact[2]), informed_exact=str(best),
                       reachable_ceiling_exact=str(ceiling))


if __name__ == '__main__':
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument('--output', type=Path, required=True)
    args = cli.parse_args()
    write_csv(args.output, list(compare()))
