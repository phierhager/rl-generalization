"""Calculate protected query capacity for uncertain binary command bindings."""

import argparse
from collections import defaultdict
from dataclasses import dataclass
from fractions import Fraction
from itertools import combinations, product
from pathlib import Path
from statistics import mean

from confirmatory.study import write_csv
from wide_transfer.offline_syndrome_latch_bound import with_execution_error


HORIZON = 9
BIT_ERRORS = Fraction(3, 2000), Fraction(3, 500)


@dataclass(frozen=True)
class Law:
    commands: tuple[int, int]
    offset: int
    toggle: int | None


PROGRAMS = tuple(Law(commands, offset, toggle) for commands in combinations(range(3), 2)
                 for offset in range(2) for toggle in (None, *commands))
WORLDS = tuple(program for program in PROGRAMS if program.toggle is not None)


def outcomes(probe, world, parity_error):
    state = {(0, 0, 0): Fraction(1)}
    for _ in range(HORIZON):
        following = defaultdict(Fraction)
        for (fitted, latent, misses), mass in state.items():
            for parity, reading_flipped in product(range(2), repeat=2):
                action = probe.commands[parity ^ reading_flipped ^ probe.offset ^ fitted]
                needed = world.commands[parity ^ world.offset ^ latent]
                errors = misses + (action != needed)
                if errors <= 1:
                    key = fitted ^ (action == probe.toggle), latent ^ (action == world.toggle), errors
                    following[key] += mass * (parity_error if reading_flipped else 1 - parity_error) / 2
        state = following
    full = sum(value for (_, _, errors), value in state.items() if not errors)
    positive = sum(state.values())
    gain = full + (positive-full)*Fraction(HORIZON-1, HORIZON)
    return positive, full, gain


def calculate():
    matrix, bounds = [], []
    for bit_error in BIT_ERRORS:
        parity_error = (1 - (1 - 2*bit_error)**3) / 2
        columns = {}
        for probe, world, full_contrast in product(PROGRAMS, WORLDS, (True, False)):
            outcome = outcomes(probe, world, parity_error if full_contrast else Fraction(1, 2))
            if probe == world and full_contrast:
                tracked = with_execution_error(HORIZON, parity_error, Fraction(0), True)
                if outcome != (tracked + (1 - parity_error)**(HORIZON-1) * parity_error,
                               (1 - parity_error)**HORIZON, tracked):
                    raise ValueError('the diagonal must reproduce independent sensor mistakes exactly')
            columns[probe, full_contrast, world] = outcome
            matrix.append(dict(bit_error=float(bit_error), probe_commands=probe.commands, probe_offset=probe.offset,
                               probe_toggle=probe.toggle, full_contrast=full_contrast, world_commands=world.commands,
                               world_offset=world.offset, world_toggle=world.toggle,
                               positive=float(outcome[0]), full=float(outcome[1]), gain=float(outcome[2])))
        capacities = [tuple(mean(columns[probe, full, world][metric] for world in WORLDS) for metric in range(3))
                      for probe, full in product(PROGRAMS, (True, False))]
        positive, all_correct, gain = (max(column) for column in zip(*capacities, strict=True))
        for budget in (0, 1, 4, 8, 9, 12, 16):
            bounds.append(dict(bit_error=float(bit_error), hidden_worlds=len(WORLDS), queries=budget,
                               positive_capacity=float(positive), all_correct_capacity=float(all_correct),
                               zero_query_gain_bound=float(gain), positive_discovery_bound=float(min(1, budget*positive)),
                               expected_gain_bound=float(min(1, budget*positive+gain))))
    return matrix, bounds


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--matrix', type=Path, required=True)
    parser.add_argument('--bounds', type=Path, required=True)
    options = parser.parse_args()
    matrix, bounds = calculate()
    write_csv(options.matrix, matrix)
    write_csv(options.bounds, bounds)
