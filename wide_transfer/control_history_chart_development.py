"""Disclosed comparison of forecasts under masked readings and held commands."""

import argparse
from concurrent.futures import ProcessPoolExecutor
from itertools import product
from pathlib import Path
from random import Random
from types import SimpleNamespace
from unittest.mock import patch

from confirmatory.study import write_csv
from wide_transfer import control_history_chart as method
from wide_transfer import event_motion_development as disclosed
from wide_transfer import event_motion_observer as predecessor
from wide_transfer import event_motion_evidence_budget as held
from wide_transfer import event_segmented_feedback as events
from wide_transfer import observed_dynamics_external as vortex


FAMILIES = (vortex.tasks.VORTEX, disclosed.first.TRAILER, disclosed.second.SLOSH)


class HeldCommand:
    guards, table = {}, {}

    def __init__(self, commands, fallback, length, seed):
        self.representation, self.fallback = self, fallback
        self.commands, self.length, self.random = commands, length, Random(seed)

    def start(self, _reading):
        return 0, self.random.choice(self.commands)

    def advance(self, context, _command, _reading):
        age, command = context
        age += 1
        return age, command if age % self.length else self.random.choice(self.commands)

    def action(self, context, _remaining, abort=False):
        return self.fallback if abort else context[1]


def case(identity):
    family, draw = identity
    fixture = (SimpleNamespace(Episodes=vortex.Episodes, reference=vortex.reference)
               if family == vortex.tasks.VORTEX else disclosed.Layout(True))
    seed = f'disclosed-command-corrected-motion:{family}:{draw}'
    world = fixture.Episodes(family, 'observation', 0, seed)
    try:
        reference, capability = fixture.reference(world), world.pressure_capability()
        commands = tuple(command for command in capability.allowed_commands if command != reference.fallback)
        trials = disclosed.discovery.Trials(world, capability, 16_000, world.baseline, lambda _: world.raw)
        with patch.object(world, 'discovery_scope', True):
            return compare(trials, reference, family, draw, commands, seed)
    finally:
        world.close()


def compare(trials, reference, family, draw, commands, seed):
    scouting = disclosed.cycle.sample(trials, reference, commands, seed, 24, 'history_chart_scout')
    layout = events.identify(scouting, commands, verify_cues=True)
    if layout is None:
        return [dict(family=family, draw=draw, arm=arm, layout=False, uniform=None, burst=None, uniform_pass=False,
                     burst_pass=False, charge=trials.world.spent, burst_checks=0)
                for arm in ('position_difference', 'autoregression', 'command_corrected')]
    plan, count = layout
    live = tuple(command for command in commands if command != plan.latch)
    source = disclosed.cycle.sample(trials, reference, live, seed, 36, 'history_chart_source')
    tester = HeldCommand(live, reference.fallback, 4, f'{seed}:held-command')
    burst = disclosed.cycle.interventions.histories(trials, tester, held.VALIDATE, 'history_chart_bursts')
    parts = tuple(part for episode in events.segments(burst, plan.cues) for part in episode)
    independent = method.samples(parts, plan, live, 8)
    rows = []
    original = predecessor.fit(plan, count, source, commands)
    comparison = original is not None and held.chart_check(original[0], count, burst, commands, original[1],
                                                            predecessor.TAG)
    rows.append(dict(family=family, draw=draw, arm='position_difference', layout=True,
                     uniform=original[1][1][1] if original is not None else None, burst=None,
                     uniform_pass=original is not None, burst_pass=comparison, charge=trials.world.spent,
                     burst_checks=len(independent[0])))
    for arm, previous_action in (('autoregression', False), ('command_corrected', True)):
        chart, uniform = method.models(plan, source, live, previous_action=previous_action)
        valid = chart is not None and len(independent[0]) >= 32
        stress = chart.error(independent) if valid else None
        rows.append(dict(family=family, draw=draw, arm=arm, layout=True, uniform=uniform, burst=stress,
                         uniform_pass=uniform is not None and uniform <= .10,
                         burst_pass=stress is not None and stress <= .10,
                         charge=trials.world.spent, burst_checks=len(independent[0])))
    return rows


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--workers', type=int, default=3)
    parser.add_argument('--smoke', action='store_true')
    parser.add_argument('--output', type=Path, required=True)
    args = parser.parse_args()
    draws = (2100749,) if args.smoke else range(2100750, 2100766)
    with ProcessPoolExecutor(max_workers=args.workers) as pool:
        write_csv(args.output, [row for batch in pool.map(case, product(FAMILIES, draws), chunksize=1) for row in batch])
