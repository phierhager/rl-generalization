"""Bound fresh numeric recovery at the registered early random clock."""

import argparse
from pathlib import Path

from confirmatory.study import write_csv
from wide_transfer import live_admission_clock_cost as entry
from wide_transfer import live_ordinary_readout_credit_external as design
from wide_transfer import observation_binding_development as binding
from wide_transfer import observation_binding_live_development as fit
from wide_transfer import observed_dynamics_service as challenges


def earliest_use(clocks, delay):
    low, high = clocks
    return max(0, high + 1 - max(low, delay)) / (high - low + 1)


def limit(clocks, target, operation):
    return max(clock for clock in range(clocks[0], clocks[1] + 1) if operation * earliest_use(clocks, clock) >= target)


def calculation():
    for family in design.NOMINATIONS:
        ordinary = entry.entry_cost(design, family)
        world = design.Episodes(family, 'stationary', 0, f'ordinary-readout-repair-clock:{family}')
        try:
            modes = len(world.pressure_capability().catalogue.names)
        finally:
            world.close()
        challenge = (modes - 1) * challenges.REPAIR_CHALLENGES
        span = ordinary['complete_reset_charge']
        clocks = ordinary['early_clock_min'], ordinary['early_clock_max']
        operation = .95
        for name, scouting in (('warm', binding.CURRENT), ('cold', fit.SOURCE)):
            fitting = scouting + binding.SCREEN + challenge
            total = ordinary['full_horizon_charge'] + span * fitting
            yield dict(**ordinary, fitting=name, scout_resets=scouting, screen_resets=binding.SCREEN,
                       command_pair_resets=challenge, shared_assessment_plan=operation,
                       earliest_approval=total, early_available_ceiling=earliest_use(clocks, total),
                       early_gain_ceiling=operation * earliest_use(clocks, total),
                       reductions_for_80=max(0, total - limit(clocks, .80, operation)),
                       reductions_for_90=max(0, total - limit(clocks, .90, operation)))


if __name__ == '__main__':
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument('--output', required=True, type=Path)
    args = cli.parse_args()
    write_csv(args.output, list(calculation()))
