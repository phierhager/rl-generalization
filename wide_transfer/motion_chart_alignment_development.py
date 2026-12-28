"""Test chart transport under a sensor edit and under a joint sensor and dynamics edit."""

import argparse
from concurrent.futures import ProcessPoolExecutor
from functools import partial
from itertools import product
from pathlib import Path
from unittest.mock import patch

import numpy as np

from confirmatory.study import write_csv
from wide_transfer import control_history_chart as history
from wide_transfer import control_history_chart_development as protected
from wide_transfer import event_motion_development as motion
from wide_transfer import event_motion_evidence_budget as validation
from wide_transfer import event_segmented_feedback as events
from wide_transfer import history_reachable_capture as reachable
from wide_transfer import motion_chart_alignment as transport
from wide_transfer import observed_dynamics_external as vortex
from wide_transfer import reachable_capture as capture
from wide_transfer import reachable_capture_development as source


class CoupledEdit:
    def update(self, command, regime, active):
        law = 'dynamics' if regime == 'observation' and active else regime
        return super().update(command, law, active)


def open_task(family, law, seed, *, compound=False):
    fixture = source.fixture(family)
    if not compound:
        return fixture, fixture.Episodes(family, law, 0, seed)
    tasks = vortex.TASKS if family == source.ROTATING else fixture.tasks
    revised = type('CompoundObservationDynamics', (CoupledEdit, tasks[family]), {})
    target, attr = (vortex, 'TASKS') if family == source.ROTATING else (fixture, 'tasks')
    with patch.object(target, attr, {**tasks, family: revised}):
        return fixture, fixture.Episodes(family, law, 0, seed)


def readouts(family, law, seed, *, compound=False, stress=None, mixed=False, use_model=None):
    fixture, world = open_task(family, law, seed, compound=compound)
    try:
        reference, cap = fixture.reference(world), world.pressure_capability()
        actions = tuple(action for action in cap.allowed_commands if action != reference.fallback)
        deadline = 14_000 if use_model is None else 26_000
        trials = motion.discovery.Trials(world, cap, deadline, world.baseline, lambda _: world.raw)
        with patch.object(world, 'discovery_scope', True):
            if stress is not None:
                actor = protected.HeldCommand(stress, reference.fallback, 4, f'{seed}:held')
                return motion.cycle.interventions.histories(trials, actor, 12, 'chart_pair_checks')
            scout = motion.cycle.sample(trials, reference, actions, seed, 24, 'chart_pair_scout')
            identified = events.identify(scout, actions, verify_cues=True)
            if identified is None:
                return None
            plan, count = identified
            commands = tuple(action for action in actions if action != plan.latch)
            logs = motion.cycle.sample(trials, reference, commands, seed, 18 if mixed else 36, 'chart_pair_source')
            if mixed:
                varied = protected.HeldCommand(commands, reference.fallback, 4, f'{seed}:mixed-source')
                logs += motion.cycle.interventions.histories(trials, varied, 18, 'chart_pair_source')
            actor = protected.HeldCommand(commands, reference.fallback, 4, f'{seed}:held')
            checks = motion.cycle.interventions.histories(trials, actor, 6, 'chart_pair_check')
        if law == 'stationary':
            boundary, model = events.fit(plan, count, logs, actions)
            if model is None:
                return None
            tested = validation.chart_check(boundary, count, checks, actions, model, events.TAG)
            fitted = boundary, model, tested
        else:
            estimate, error = history.models(plan, logs, commands, previous_action=True)
            held = tuple(part for episode in events.segments(checks, plan.cues) for part in episode)
            checked = history.samples(held, plan, commands, 8)
            if estimate is None or error > .10 or len(checked[0]) < 32 or estimate.error(checked) > .10:
                return None
            records = tuple(part for episode in events.segments(logs, plan.cues) for part in episode)
            converted = reachable.coordinate_model(estimate, commands, plan, records)
            if converted is None:
                return None
            fitted = plan, converted[1], converted[0]
        if use_model is None:
            return fitted
        with patch.object(world, 'discovery_scope', True):
            return use_model(trials, reference, fitted, count, logs, seed)
    finally:
        world.close()


def pairs(original, changed, earlier, later, commands, decode, coordinates):
    base, target = [], []
    for left, right in zip(original, changed, strict=True):
        old_words, old_actions = left
        new_words, new_actions = right
        if old_actions != new_actions:
            raise ValueError('the chart comparison must apply identical held commands')
        for index, command in enumerate(old_actions, 1):
            if (command in commands and index < min(len(old_words), len(new_words))
                    and {*old_words[index - 1:index + 1]}.isdisjoint((*earlier.cues, earlier.settled))
                    and {*new_words[index - 1:index + 1]}.isdisjoint((*later.cues, later.settled))):
                base.append(decode(old_words[index]))
                target.append(coordinates.state(new_words[index - 1], new_words[index], command))
    return np.asarray(base), np.asarray(target)


def case(identity, *, mixed=False):
    family, compound, draw = identity
    seed = f'disclosed-motion-chart-alignment:{family}:{draw}'
    old = readouts(family, 'stationary', f'{seed}:earlier', mixed=mixed)
    new = readouts(family, 'observation', f'{seed}:current', compound=compound)
    result = dict(family=family, compound=compound, mixed=mixed, draw=draw, old_chart=old is not None,
                  new_chart=new is not None, old_chart_stress=bool(old and old[2]), supported_alignment=False,
                  supported_jointly=False, fit=None, horizon_check=None, transition_check=None,
                  condition=None, matches=0, raw_transfer_error=None, unaligned_error=None, trained_pairs_error=None)
    if old is None or new is None:
        return result
    previous, first, _ = old
    current, second, coordinates = new
    alignment = transport.align(first, second)
    if alignment is None:
        return result
    commands = first[5]
    validation = f'{seed}:paired-checks'
    left = readouts(family, 'stationary', validation, stress=commands)
    right = readouts(family, 'observation', validation, compound=compound, stress=commands)
    raw, observed = pairs(left, right, previous, current, commands, capture.Reachability(first).decode, coordinates)
    if len(raw) < 64:
        return result
    fit = np.column_stack((raw[::2], np.ones(len(raw[::2]))))
    supervised, *_ = np.linalg.lstsq(fit, observed[::2], rcond=None)
    test = np.column_stack((raw[1::2], np.ones(len(raw[1::2]))))
    result.update(supported_alignment=alignment.supported, supported_jointly=alignment.supported and old[2],
                  fit=alignment.fit_error, horizon_check=alignment.check_error,
                  transition_check=alignment.transition_error, condition=alignment.condition, matches=len(raw),
                  raw_transfer_error=transport.discrepancy(alignment.move(raw[1::2]), observed[1::2]),
                  unaligned_error=transport.discrepancy(raw[1::2], observed[1::2]),
                  trained_pairs_error=transport.discrepancy(test @ supervised, observed[1::2]))
    return result


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--workers', type=int, default=3)
    parser.add_argument('--output', type=Path, required=True)
    parser.add_argument('--smoke', action='store_true')
    parser.add_argument('--mixed-source', action='store_true')
    args = parser.parse_args()
    draws = (2100819,) if args.smoke else range(2100820, 2100836)
    with ProcessPoolExecutor(max_workers=args.workers) as pool:
        evaluate = partial(case, mixed=args.mixed_source)
        write_csv(args.output, list(pool.map(evaluate, product(protected.FAMILIES, (False, True), draws), chunksize=1)))
