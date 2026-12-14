"""Compare how a checked motion chart supplies targets and plans for terminal capture."""

import argparse
from concurrent.futures import ProcessPoolExecutor
from functools import partial
from itertools import product
from pathlib import Path
from unittest.mock import patch

import numpy as np

from confirmatory.study import write_csv
from wide_transfer import cyclic_motion as periods
from wide_transfer import cyclic_motion_service as cycle
from wide_transfer import event_motion_development as motion
from wide_transfer import event_segmented_feedback as events
from wide_transfer import evidence_selected_control as discovery
from wide_transfer import motion_target_geometry as geometry
from wide_transfer import readout_decision_selection as admission


TAG = 'compiled_terminal_capture_feedback'


class TargetFeedback(geometry.Feedback):
    def __init__(self, model, *, settled, terminal):
        super().__init__(model, settled=settled)
        self.terminal = terminal

    def cost(self, deviations):
        if not self.terminal:
            return super().cost(deviations)
        costs = np.square(deviations) @ np.array((3., 1.))
        return (costs + .02 * np.arange(len(costs))[:, None]).min(axis=0)


class Controller(events.Controller):
    settled = False
    terminal = True

    def __init__(self, reference, plan, model, policies, evidence, *, seed=None):
        super().__init__(reference, plan, model, policies, evidence, seed=seed)
        self.feedback = TargetFeedback(model, settled=self.settled, terminal=self.terminal)


class Settled(Controller):
    settled = True
    terminal = False


class SettledTerminal(Settled):
    terminal = True


ACTORS = {(False, False): events.Controller, (True, False): Controller,
          (False, True): Settled, (True, True): SettledTerminal}


def restore(reference, _horizon, rules, *, evidence=False, actor):
    layout, parameters, bindings = rules[0][0][2]
    return discovery.base.DeadlineController(actor(reference, periods.Calendar(*layout), parameters, bindings, evidence))


def fit(layout, family, law, seed):
    world = layout.Episodes(family, law, 0, f'{seed}:motion')
    try:
        reference, capability = layout.reference(world), world.pressure_capability()
        commands = tuple(action for action in capability.allowed_commands if action != reference.fallback)
        trials = discovery.Trials(world, capability, 18_000, world.baseline, lambda _: world.raw)
        with patch.object(world, 'discovery_scope', True):
            source = cycle.sample(trials, reference, commands, seed, 24, 'terminal_target_events')
            detected = events.identify(source, commands, verify_cues=True)
            if detected is None:
                return None, None, None, world.spent
            boundary, count = detected
            active = tuple(action for action in commands if action != boundary.latch)
            logs = cycle.sample(trials, reference, active, seed, 36, 'terminal_target_motion')
            plan, parameters = events.fit(boundary, count, logs, commands)
            return plan, count, parameters, world.spent
    finally:
        world.close()


def goals(layout, family, law, seed, plan, count, parameters, spent, actor):
    world = layout.Episodes(family, law, 0, f'{seed}:goals')
    try:
        with patch.object(world, 'discovery_scope', True):
            reference, capability = layout.reference(world), world.pressure_capability()
            trials = discovery.Trials(world, capability, 18_000 - spent, world.baseline, lambda _: world.raw)
            rules, error = events.goals(trials, reference, plan, count, parameters, seed,
                                        controller=actor, tag=TAG)
        return rules, error, spent + world.spent
    finally:
        world.close()


def case(identity):
    family, law, jitter, draw = identity
    layout = motion.Layout(jitter)
    seed = f'disclosed-terminal-capture-criterion:{family}:{draw}'
    plan, count, parameters, spent = fit(layout, family, law, seed)
    routes = []
    for (terminal, settled), actor in ACTORS.items():
        rules, error, charged = (goals(layout, family, law, seed, plan, count, parameters, spent, actor)
                                 if parameters else ((), None, spent))
        with (patch.object(admission, 'restore', partial(restore, actor=actor)),
              patch.object(admission.pressure, 'RESET_REPEATS', 16)):
            result = admission.admit_and_assess(layout, family, law, seed, rules, charged)
        tracker = TargetFeedback(parameters, settled=settled, terminal=terminal) if parameters else None
        routes.append(dict(family=family, law=law, jitter=jitter, draw=draw, terminal=terminal, settled=settled,
                           chart=parameters[0] if parameters else None, axis=parameters[7] if parameters else None,
                           tilted=bool(tracker and tracker.settled),
                           credit_error=error, gain=result['offered'],
                           raw=result['losses'], fitting=charged, status=result['audit']['status']))
    return routes


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output', type=Path, required=True)
    parser.add_argument('--workers', type=int, default=2)
    parser.add_argument('--smoke', action='store_true')
    args = parser.parse_args()
    draws = (2096743,) if args.smoke else range(2096750, 2096758)
    roster = product((motion.second.SLOSH, motion.first.TRAILER), ('stationary', 'dynamics'), (False, True), draws)
    with ProcessPoolExecutor(max_workers=args.workers) as pool:
        write_csv(args.output, [row for batch in pool.map(case, roster, chunksize=2) for row in batch])
