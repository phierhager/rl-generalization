"""Check ordered-pair opportunity and pressure coverage of the frozen readmission assay."""

import argparse
from fractions import Fraction
from itertools import permutations
from math import prod
from pathlib import Path

from confirmatory.study import write_csv
from wide_transfer import live_frame_memory_external as design
from wide_transfer.observed_dynamics_service import REPAIR_CHALLENGES, pressure


FAULTS = {'aliased': (19, 5, (1, 3)), 'misdirected': (31, 7, (2, 3))}


def delay_bounds(commands, steps, pair, onset, delay):
    outcomes = []
    for order in permutations(commands):
        cycle = pressure.command_cycle(order)
        for phase in range(len(cycle)):
            actions = tuple(cycle[(index+phase) % len(cycle)] for index in range(steps))
            first = next((age for age in range(onset,steps) if actions[age-1:age+1] == pair), None)
            if first is None or first+delay >= steps:
                raise ValueError('the complete probe is too short for the declared delayed consequence')
            outcomes.append(first+delay+1)
    return min(outcomes), max(outcomes)


def sensitivities():
    for family in design.NOMINATIONS:
        process = design.TASKS[family]
        for law, (onset, delay, strata) in FAULTS.items():
            world = design.Episodes(family, law, 0, 'frozen-readmission-design-inspection')
            try:
                reference = design.reference(world)
                capability = world.pressure_capability()
                commands = tuple(sorted(set(capability.allowed_commands)-{reference.fallback}))
                full = world.interface.horizon
                pair = (process.repeated, process.repeated) if law == 'aliased' else (process.redirect, process.repeated)
                lower, upper = delay_bounds(commands, full-1, pair, onset, delay)
                catalogue = capability.catalogue
                delivery = {mode:sum(Fraction(str(weights[index])) for index in strata)
                            for mode, weights in zip(catalogue.names, catalogue.mixtures, strict=True)}
                absence = prod((1-probability)**REPAIR_CHALLENGES for mode, probability in delivery.items()
                               if mode != catalogue.ordinary)
                yield dict(family=family, law=law, episode_length=full, ordinary=float(delivery[catalogue.ordinary]),
                           **{mode:float(p) for mode,p in delivery.items() if mode != catalogue.ordinary},
                           checks_per_mode=REPAIR_CHALLENGES, early_detection_actions=lower, late_detection_actions=upper,
                           protected_miss_fraction=float(absence), total_budget=(full+1)*REPAIR_CHALLENGES*(len(delivery)-1))
            finally:
                world.close()


if __name__ == '__main__':
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument('--output', type=Path, required=True)
    args = cli.parse_args()
    design.lock()
    write_csv(args.output, list(sensitivities()))
