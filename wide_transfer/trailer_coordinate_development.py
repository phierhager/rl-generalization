"""Measure whether protected reports identify controllable trailer coordinates."""

import argparse
from concurrent.futures import ProcessPoolExecutor
from dataclasses import dataclass
from itertools import product
from pathlib import Path
from unittest.mock import patch

import numpy as np

from confirmatory.study import write_csv
from wide_transfer import aggregate_fragment_credit as segments
from wide_transfer import evidence_selected_control as discovery
from wide_transfer import public_role_interventions as interventions
from wide_transfer import public_rooted_role_external as design


SOURCE, CONTINUATION = 36, 60
HORIZONS = (1, 4, 8)


@dataclass(frozen=True)
class Coordinates:
    radix: int
    seam: int

    def decode(self, words):
        if self.radix == 1:
            return words[..., None].astype(float)
        first, second = np.divmod(words - self.seam, self.radix)
        return np.stack((first, second), axis=-1).astype(float)


@dataclass(frozen=True)
class Dynamics:
    center: object
    scale: object
    coefficients: object
    passive: object


def interior_transitions(histories, period):
    for words, commands in histories:
        for age, command in enumerate(commands):
            if age % period and (age + 1) % period:
                yield words[age], command, words[age + 1]


def recorded(identity):
    family, law, draw, skip_reset = identity
    seed = f'disclosed-controlled-ordinal-trailer:{family}:{draw}'
    world = design.Episodes(family, law, 0, seed)
    try:
        capability = world.pressure_capability()
        reference = design.reference(world)
        commands = tuple(action for action in capability.allowed_commands if action != reference.fallback)
        factory = discovery.base.exploration.Uniform
        trials = discovery.Trials(world, capability, (SOURCE + CONTINUATION) * (world.interface.horizon + 1),
                                  world.baseline, lambda _: world.raw)
        with patch.object(world, 'discovery_scope', True):
            scout = factory(commands, reference.fallback, f'{seed}:full')
            source = interventions.histories(trials, scout, SOURCE, 'trailer_clock')
            if skip_reset:
                with patch.object(segments.periods, 'within_blocks', interior_transitions):
                    plan = segments.calendar(source, commands)
            else:
                plan = segments.calendar(source, commands)
            if not plan:
                return None, (), commands, world.spent
            informed = factory(tuple(command for command in commands if command != plan.latch),
                               reference.fallback, f'{seed}:continuous')
            evidence = interventions.histories(trials, informed, CONTINUATION, 'trailer_motion')
        return plan, evidence, commands, world.spent
    finally:
        world.close()


def blocks(records, plan, commands, horizon):
    first, sequence, final = [], [], []
    available = {command: index for index, command in enumerate(commands)}
    special = {*plan.cues, plan.settled}
    for readings, actions in records:
        for age in range(len(readings) - horizon):
            if age // plan.period != (age + horizon) // plan.period:
                continue
            path = readings[age:age + horizon + 1]
            if any(word in special for word in path):
                continue
            first.append(path[0])
            final.append(path[-1])
            sequence.append([available[command] for command in actions[age:age + horizon]])
    return np.asarray(first), np.asarray(sequence), np.asarray(final)


def fit(coordinate, evidence, action_count):
    before, actions, after = evidence
    current, target = coordinate.decode(before), coordinate.decode(after)
    center, scale = current.mean(axis=0), current.std(axis=0)
    if min(scale) < .9:
        return None
    current, target = (current - center) / scale, (target - center) / scale
    indicators = np.eye(action_count)[actions[:, 0]]
    x = np.column_stack((current, indicators))
    passive = np.column_stack((current, np.ones(len(current))))
    def regress(regressor):
        gram = regressor.T @ regressor
        return np.linalg.solve(gram + .01 * np.eye(gram.shape[0]), regressor.T @ target)
    return Dynamics(center, scale, regress(x), regress(passive))


def diagnose(coordinate, model, data, action_count):
    initial, actions, final = data
    start = (coordinate.decode(initial) - model.center) / model.scale
    target = (coordinate.decode(final) - model.center) / model.scale
    state, passive = start.copy(), start.copy()
    for step in actions.T:
        state = np.column_stack((state, np.eye(action_count)[step])) @ model.coefficients
        passive = np.column_stack((passive, np.ones(len(passive)))) @ model.passive
    return tuple(float(np.square(predict - target).mean()) for predict in (state, passive, start))


def search(folds, commands):
    data = tuple(folds[i][1][j] for i in (0, 1) for j in (0, 2))
    vocabulary = np.unique(np.concatenate(data))
    candidates = []
    for radix in range(9, 161):
        unique = np.unique(vocabulary % radix)
        gaps = np.diff(np.r_[unique, unique[0] + radix])
        seam = int(unique[(np.argmax(gaps) + 1) % len(unique)])
        for shift in dict.fromkeys((0, seam)):
            candidate = Coordinates(radix, shift)
            errors = []
            for first, second in ((0, 1), (1, 0)):
                model = fit(candidate, folds[first][1], len(commands))
                if model is None:
                    break
                predicted, _, frozen = diagnose(candidate, model, folds[second][4], len(commands))
                errors.append(predicted / max(frozen, 1e-8))
            if len(errors) == 2:
                candidates.append((max(errors), candidate.radix, candidate.seam, candidate))
    return min(candidates)[-1] if candidates else None


def controllable(model):
    size = len(model.center)
    drift = model.coefficients[:size].T
    moves = model.coefficients[size:].T
    difference = moves[:, 1:] - moves[:, :1]
    one = np.linalg.svd(difference, compute_uv=False)
    twice = np.linalg.svd(np.column_stack((difference, drift @ difference)), compute_uv=False)
    return tuple(one.tolist()), tuple(twice.tolist())


def case(identity):
    family, law, draw, skip_reset = identity
    plan, histories, all_commands, charged = recorded(identity)
    base = dict(family=family, law=law, draw=draw, calendar=bool(plan), skip_reset=skip_reset, charged=charged)
    if not plan:
        return [dict(base, representation='none')]
    commands = tuple(command for command in all_commands if command != plan.latch)
    folds = [{h: blocks(histories[fold::3], plan, commands, h) for h in HORIZONS} for fold in range(3)]
    if min(len(fold[8][0]) for fold in folds) < 32:
        return [dict(base, representation='insufficient_motion')]
    candidate = search(folds, commands)
    fitted = tuple(np.concatenate((folds[0][1][i], folds[1][1][i])) for i in range(3))
    measurements = []
    for label, coordinate in (('split', candidate), ('whole', Coordinates(1, 0))):
        if coordinate is None:
            continue
        model = fit(coordinate, fitted, len(commands))
        if model is None:
            continue
        one, two = controllable(model)
        for horizon in HORIZONS:
            forecast, uncontrolled, persistence = diagnose(coordinate, model, folds[2][horizon], len(commands))
            measurements.append(dict(base, representation=label, radix=coordinate.radix, seam=coordinate.seam,
                                     horizon=horizon, forecast=forecast, no_action=uncontrolled, persistence=persistence,
                                     direct_second=one[1] if len(one) > 1 else None,
                                     propagated_second=two[1] if len(two) > 1 else None))
    return measurements or [dict(base, representation='none')]


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output', type=Path, required=True)
    parser.add_argument('--workers', type=int, default=3)
    parser.add_argument('--skip-reset-actions', action='store_true')
    args = parser.parse_args()
    start = 2089624 if args.skip_reset_actions else 2089610
    selection = (args.skip_reset_actions,)
    relevant = product((design.tasks.TRAILER,), ('stationary', 'dynamics', 'observation', 'actions'), range(start, start + 8), selection)
    controls = product((design.tasks.MANIFOLD, design.tasks.HEDGE), ('stationary', 'observation'), range(start + 8, start + 12), selection)
    with ProcessPoolExecutor(max_workers=args.workers) as pool:
        write_csv(args.output, [row for cases in pool.map(case, (*relevant, *controls), chunksize=2) for row in cases])
