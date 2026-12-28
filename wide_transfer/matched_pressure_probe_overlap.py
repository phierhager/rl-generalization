"""Measure protected probe overlap independently of learning and release."""

import argparse
from itertools import combinations, product
from pathlib import Path
from random import Random
from statistics import mean

from confirmatory.study import write_csv
from wide_transfer import live_terminal_repair_study as service
from wide_transfer import matched_pressure_transfer_external as design
from wide_transfer import public_takeaway_service as pressure
from wide_transfer.pressure_spacing_bound import DEADLINE, PERIOD


LAWS = 'aliased', 'misdirected'
FIRST, DRAWS = 2275100, 48


def challenge(family, law, draw):
    seed = f'prospective-probe-overlap:{family}:{law}:{draw}'
    world = design.Episodes(family, law, 0, seed)
    try:
        reference = design.reference(world)
        capability = world.pressure_capability()
        commands = tuple(command for command in capability.allowed_commands if command != reference.fallback)
        modes = [mode for mode in capability.catalogue.names if mode != capability.catalogue.ordinary]
        Random(f'{seed}:count-pressure').shuffle(modes)
        trials = pressure.cycle.discovery.Trials(world, capability, len(modes) * (world.interface.horizon + 1),
                                                  world.baseline, lambda _: world.raw)
        check = pressure.cycle.graph.previous.cue.sequence_probe
        outcomes = {}
        with service.fault_clock(world):
            for index, mode in enumerate(modes):
                stage = pressure.probes.Probe(commands, reference.fallback, 'all_pairs', f'{seed}:circuit:{index}:0',
                                              world.interface.horizon)
                actor = pressure.cycle.discovery.base.DeadlineController(stage)
                start = world.spent
                requested, _, raw, charge, valid = check(trials, actor, mode, commands)
                if requested != mode or not valid or world.discovery_scope or world.spent != start + charge:
                    raise ValueError('the overlap audit requires complete authenticated protected mode evidence')
                outcomes[mode] = raw < world.baseline
        return outcomes, world.spent
    finally:
        world.close()


def report():
    scale = min(DEADLINE, PERIOD - DEADLINE) / PERIOD
    for family, law in product(design.NOMINATIONS, LAWS):
        sampled = [challenge(family, law, draw) for draw in range(FIRST, FIRST + DRAWS)]
        modes = sorted(sampled[0][0])
        for first, second in combinations(modes, 2):
            joint = mean(row[first] and row[second] for row, _ in sampled)
            yield dict(family=family, law=law, first=first, second=second, draws=len(sampled),
                       first_detect=mean(row[first] for row, _ in sampled), second_detect=mean(row[second] for row, _ in sampled),
                       joint=joint, ideal_timely_lift=scale * joint, mean_charge=mean(charge for _, charge in sampled))


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output', required=True, type=Path)
    args = parser.parse_args()
    design.lock()
    write_csv(args.output, list(report()))
