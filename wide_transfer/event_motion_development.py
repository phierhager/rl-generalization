"""Compare fixed and detected renewal times in two disclosed physical mechanisms."""

import argparse
from bisect import bisect_right
from concurrent.futures import ProcessPoolExecutor
from itertools import product
from pathlib import Path
from unittest.mock import patch

from confirmatory.study import write_csv
from wide_transfer import aggregate_fragment_credit as fragments
from wide_transfer import cyclic_motion as periods
from wide_transfer import cyclic_motion_service as cycle
from wide_transfer import evidence_selected_control as discovery
from wide_transfer import event_segmented_feedback as events
from wide_transfer import public_cue_transfer_external_panel as panel
from wide_transfer import public_program_external_tasks as second
from wide_transfer import public_rooted_role_external_tasks as first
from wide_transfer import readout_decision_selection as admission
from wide_transfer import trailer_coordinate_development as coordinate
from wide_transfer import trailer_feedback_development as feedback
from wide_transfer.envelope_panel import Family
from wide_transfer.scope_monitor_tasks import FAST


class Starts:
    jitter = False

    def initialize(self):
        super().initialize()
        self.boundaries = (0, *(step * self.period + (self.rng.randint(-4, 4) if self.jitter else 0)
                                 for step in range(1, self.rounds)))

    def stage(self):
        block = bisect_right(self.boundaries, self.age) - 1
        return block, self.age - self.boundaries[block]


class Trailer(Starts, first.ArticulatedCapture):
    def observe(self, regime, active):
        block, phase = self.stage()
        if self.age >= self.horizon - 1:
            reading = 0
        elif not phase:
            reading = 1 + self.demands[block]
        elif self.locked:
            reading = self.LATCHED
        else:
            masked = regime == 'observation' and active
            reading = self.READ + self.quantize(self.lateral, masked) * self.BINS + self.quantize(self.angle, masked)
        return self.coded(reading, regime, active)

    def update(self, command, regime, active):
        block, phase = self.stage()
        if not phase:
            self.lateral, self.angle = self.starts[block]
            self.locked = False
        elif not self.locked:
            if command == FAST:
                target = self.DEMANDS[self.demands[block]] * (-1 if regime == 'objective' and active else 1)
                error = 3.8 * max(0., abs(self.lateral - target) - .092) + 2.2 * max(0., abs(self.angle) - .20)
                self.credit += self.grade * max(0., 1. - error)
                self.locked = True
            else:
                self.lateral, self.angle = first.reverse_step(self.lateral, self.angle, command,
                                                              regime == 'dynamics' and active, self.winds[self.age])
                self.locked = abs(self.angle) > 1.09 or abs(self.lateral) > 1.16
        self.fault(command)


class Slosh(Starts, second.SloshCapture):
    def observe(self, regime, active):
        block, tick = self.stage()
        reading = 0
        if self.age < self.horizon - 1:
            if tick == 0:
                reading = 1 + self.wanted[block]
            elif self.locked:
                reading = self.STOP
            else:
                speed = 0. if regime == 'observation' and active else self.speed
                reading = self.BODY + self.BINS * self.bin(self.position) + self.bin(speed)
        return self.coded(reading, regime, active)

    def update(self, command, regime, active):
        block, tick = self.stage()
        if tick == 0:
            self.position, self.speed = self.starts[block]
            self.locked = False
        elif not self.locked:
            if command == FAST:
                target = self.TARGETS[self.wanted[block]] * (-1 if regime == 'objective' and active else 1)
                loss = 3.5 * max(0., abs(self.position - target) - .079) + 3.7 * max(0., abs(self.speed) - .089)
                self.credit += self.grade * max(0., 1. - loss)
                self.locked = True
            else:
                self.position, self.speed = second.coast(self.position, self.speed, command,
                                                          regime == 'dynamics' and active, self.wind[self.age])
                self.locked = abs(self.position) > .96
        self.fault(command)


class JitteredTrailer(Trailer):
    jitter = True


class JitteredSlosh(Slosh):
    jitter = True


class Layout:
    def __init__(self, jitter):
        self.tasks = {first.TRAILER: JitteredTrailer if jitter else Trailer, second.SLOSH: JitteredSlosh if jitter else Slosh}
        self.families = {name: Family(task.horizon, task.baseline, True) for name, task in self.tasks.items()}
        self.reference = panel.reference

    def Episodes(self, family, law, switch, seed):
        with patch.multiple(panel, TASKS=self.tasks, FAMILIES=self.families):
            return panel.Episodes(family, law, switch, seed)

    def ceiling(self, family, _law):
        return self.tasks[family].ceiling


def learn(layout, family, law, seed, event_indexed, *, verify_cues=False):
    world = layout.Episodes(family, law, 0, f'{seed}:fit')
    try:
        reference, capability = layout.reference(world), world.pressure_capability()
        commands = tuple(action for action in capability.allowed_commands if action != reference.fallback)
        trials = discovery.Trials(world, capability, 18_000, world.baseline, lambda _: world.raw)
        with patch.object(world, 'discovery_scope', True):
            first_batch = cycle.sample(trials, reference, commands, seed, 24, 'pre_capture_layout')
            if event_indexed:
                layout_proof = events.identify(first_batch, commands, verify_cues=verify_cues)
                plan, count = layout_proof if layout_proof else (None, None)
            else:
                with patch.object(periods, 'within_blocks', coordinate.interior_transitions):
                    plan = fragments.calendar(first_batch, commands)
                count = None
            if not plan:
                return False, (), world.spent
            active = tuple(action for action in commands if action != plan.latch)
            logs = cycle.sample(trials, reference, active, seed, 36, 'capture_motion')
            if event_indexed:
                plan, parameters = events.fit(plan, count, logs, commands)
            else:
                parameters = feedback.fit_motion(plan, logs, commands, affine=True)
            if parameters is None:
                return True, (), world.spent
            if event_indexed:
                rules, _ = events.goals(trials, reference, plan, count, parameters, seed)
            else:
                fitted = feedback.learn_goals(trials, reference, plan, parameters, seed, pooled=False)
                rules = fitted['cue'][0] if fitted else ()
            return True, rules, world.spent
    finally:
        world.close()


def case(identity):
    family, law, jitter, draw, verify_cues = identity
    layout = Layout(jitter)
    seed = f'disclosed-variable-capture-events:{family}:{draw}'
    rows = []
    for event_indexed in (False, True):
        frame, rules, charge = learn(layout, family, law, seed, event_indexed, verify_cues=verify_cues)
        restore = events.restore if event_indexed else feedback.restore
        with patch.object(admission, 'restore', restore), patch.object(admission.pressure, 'RESET_REPEATS', 16):
            result = admission.admit_and_assess(layout, family, law, seed, rules, charge)
        rows.append(dict(family=family, law=law, draw=draw, jitter=jitter, event_indexed=event_indexed, frame=frame,
                         proposed=bool(rules), fitting=charge, gain=result['offered'], raw_losses=result['losses'],
                         status=result['audit']['status']))
    return rows


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output', required=True, type=Path)
    parser.add_argument('--workers', type=int, default=3)
    parser.add_argument('--smoke', action='store_true')
    parser.add_argument('--verified-cues', action='store_true')
    args = parser.parse_args()
    laws = ('stationary',) if args.smoke else ('stationary', 'dynamics', 'observation')
    if args.verified_cues:
        draws = range(2096670, 2096671) if args.smoke else range(2096680, 2096696)
    else:
        draws = range(2096600, 2096601) if args.smoke else range(2096610, 2096626)
    roster = product((first.TRAILER, second.SLOSH), laws, (False, True), draws, (args.verified_cues,))
    with ProcessPoolExecutor(max_workers=args.workers) as pool:
        write_csv(args.output, [row for batch in pool.map(case, roster) for row in batch])
