"""Test whether a measured numerical direction supports useful feedback."""
from concurrent.futures import ProcessPoolExecutor
from dataclasses import dataclass
from functools import partial
from itertools import product
import argparse
import json
from pathlib import Path
from statistics import mean, median

import numpy as np

from wide_transfer import interventional_motion_external_panel as tasks
from wide_transfer import sequential_readout_entry as admission
from wide_transfer import numerical_action_effect_diagnostic as numeric
from unittest.mock import patch
from wide_transfer.decision_guard import EvidenceEpisodes
from wide_transfer.envelope_learner import DeadlineController
from wide_transfer.interventional_motion import Uniform, transitions
from wide_transfer.reset_receipt_development import authenticated_reset
from wide_transfer.transport_learner import CheckedTrials


DRAWS = {'offset': (1958340, 1958341), 'event': (1958360, 1958361)}
LAWS = {'offset': ('stationary', 'dynamics', 'objective'),
        'event': ('stationary', 'dynamics', 'objective', 'observation')}
DISCOVERY = 24
SEARCH_TRIALS = 3
ASSESS = 32


def record(world, reader, actor):
    capability = world.pressure_capability()
    trial, raw, _, verified = authenticated_reset(world, reader, actor, capability.catalogue.ordinary,
                                              world.baseline, lambda _:world.raw)
    if not verified or raw < world.baseline:
        raise ValueError('feedback engineering encountered an invalid pressure assignment or a floor loss')
    return np.asarray(transitions(trial), dtype=np.int64), raw


def plateau(path):
    repeats = np.flatnonzero(path[:, 0] != path[-1, 0])
    start = int(repeats[-1])+1 if len(repeats) else 0
    return start if len(path)-start >= 6 and len(set(path[start:, 1])) >= 2 else None


def detect_gate(paths, radix, gate_evidence):
    intervals = []
    ordinary = []
    for path in paths:
        stop = plateau(path)
        trials = path if stop is None else path[:stop]
        jumps = trials[:, 2]//radix-trials[:, 0]//radix
        point = int(np.argmax(jumps))
        intervals.append((jumps[point], trials[point, 2]%radix))
        ordinary.extend((dx, trial[2]%radix) for index, (dx, trial) in enumerate(zip(jumps, trials, strict=True))
                        if index != point and 0 < trial[2]%radix < radix-1)
    if not ordinary:
        return None
    step, levels = np.asarray(ordinary).T
    inputs = np.column_stack((levels, np.ones(len(levels))))
    first = np.linalg.lstsq(inputs, step, rcond=None)[0]
    residual = abs(inputs@first-step)
    usable = residual <= np.quantile(residual, .85)
    slope, offset = np.linalg.lstsq(inputs[usable], step[usable], rcond=None)[0]
    adjusted = [delta-(slope*level+offset) for delta, level in intervals]
    jump = round(median(adjusted))
    if gate_evidence == 'offset':
        error = max(2., 3*median(abs(inputs@np.array((slope, offset))-step)))
        supported = sum(abs(value-jump) <= error for value in adjusted)
        if jump < 8 or supported < .75*len(paths) or 6*median(abs(step)) >= jump:
            return None
    else:
        ordinary_upper = float(np.quantile(abs(step), .9))
        if jump < 8 or jump < 5*ordinary_upper:
            return None
        supported = 0
        for path in paths:
            observed = path[:, 2]//radix-path[:, 0]//radix
            supported += sum(observed >= jump/2) == 1
        if supported < .9*len(paths):
            return None
    return jump, jump/2

def commit_command(paths):
    counts = {int(path[index, 1]) for path in paths if (index:=plateau(path)) is not None}
    votes = {action:sum(int(path[index, 1]) == action for path in paths if (index:=plateau(path)) is not None) for action in counts}
    ranked = sorted(votes.items(), key=lambda item:(-item[1], item[0]))
    if ranked and ranked[0][1] >= .70*len(paths):
        return ranked[0][0]
    return None


def encoding(paths, commands, gate_evidence):
    folds = [numeric.examples(paths[offset::3], commands, 1) for offset in range(3)]
    candidates = []
    for representation in numeric.REPRESENTATIONS:
        if representation[0] != 'residue':
            continue
        value = numeric.screen(folds, representation)
        if value is not None:
            candidates.append((value, representation[1]))
    if not candidates:
        return None
    lift, radix = max(candidates)
    if lift < .1:
        return None
    gates = [detect_gate(paths[offset::2], radix, gate_evidence) for offset in range(2)]
    commands_agree = [commit_command(paths[offset::2]) for offset in range(2)]
    if None in gates or None in commands_agree or commands_agree[0] != commands_agree[1]:
        return None
    tolerance = 3 if gate_evidence == 'offset' else .15*min(gate[0] for gate in gates)
    if abs(gates[0][0]-gates[1][0]) > tolerance:
        return None
    joint = detect_gate(paths, radix, gate_evidence)
    return (radix, *joint, commands_agree[0], lift) if joint is not None else None


def sensor(observation, radix, shift, threshold, ready=False, previous=None):
    position, velocity = divmod(int(observation), radix)
    ready = ready or previous is not None and position-previous >= threshold
    return float(position-shift*ready), float(velocity), ready


@dataclass
class Dynamics:
    radix: int
    shift: int
    threshold: float
    commit: int
    actions: tuple
    fit: object
    rest: float
    movement_scale: float
    targets: tuple

    def read(self, observation, ready=False, previous=None):
        return sensor(observation, self.radix, self.shift, self.threshold, ready, previous)


def dynamics(paths, commands, description):
    radix, shift, threshold, commit, _ = description
    permitted = tuple(command for command in commands if command != commit)
    rows = []
    onehot = dict(zip(commands, np.eye(len(commands)), strict=True))
    for path in paths:
        stop = plateau(path)
        data = path if stop is None else path[:stop]
        if len(data) < 2:
            continue
        x0, v0, g0 = sensor(data[0, 0], radix, shift, threshold)
        x1, v1, g1 = sensor(data[0, 2], radix, shift, threshold, g0, x0+shift*g0)
        for previous, current in zip(data, data[1:]):
            x2, v2, g2 = sensor(current[2], radix, shift, threshold, g1, x1+shift*g1)
            if g0 == g1 == g2:
                rows.append((x1, v0, v1, v2, x2-x1, int(previous[1]), int(current[1])))
            x0, v0, g0, x1, v1, g1 = x1, v1, g1, x2, v2, g2
    if not rows:
        return None
    x, v0, v1, v2, delta, a0, a1 = map(np.array, zip(*rows, strict=True))
    features = np.column_stack((v0, v1, np.ones(len(x)), np.array([onehot[int(a)] for a in a0]),
                              np.array([onehot[int(a)] for a in a1])))
    fit = np.linalg.lstsq(features, v2, rcond=None)[0]
    movement, offset = np.linalg.lstsq(np.column_stack((v2, np.ones(len(x)))), delta, rcond=None)[0]
    if movement < .05:
        return None
    lo, hi = np.quantile(x, [.02, .98])
    pad = .25*(hi-lo)
    targets = tuple(sorted({round(target) for target in np.linspace(lo-pad, hi+pad, 17)}))
    return Dynamics(radix, shift, threshold, commit, permitted, fit, float(-offset/movement), float(movement), targets)


class Feedback:
    guards, table = {}, {}
    def __init__(self, model, commands, target, fallback):
        self.model, self.fallback, self.target = model, fallback, target
        self.representation = self
        self.options = dict(zip(commands, np.eye(len(commands)), strict=True))
        self.none = np.zeros(len(commands))

    def start(self, token):
        x, v, gate = self.model.read(token[0])
        return (x, v, v, gate, None, False)

    def advance(self, state, command, token):
        x, v, gate = self.model.read(token[0], state[3], state[0]+self.model.shift*state[3])
        return (x, v, state[1], gate, command, state[-1] or command == self.model.commit and state[3])

    def action(self, state, remaining, abort=False):
        if abort:
            return self.fallback
        x, v, prior, gate, last, finished = state
        if finished:
            return self.model.actions[0]
        dx = self.target-x
        now_speed = (v-self.model.rest)*self.model.movement_scale
        if gate and abs(dx) <= 2. and abs(now_speed) <= 2.:
            return self.model.commit
        velocity = self.model.rest+max(-4., min(4., .28*dx))/self.model.movement_scale
        old = self.options.get(last, self.none)
        def mistake(action):
            features = np.r_[prior, v, 1., old, self.options[action]]
            return abs(float(features@self.model.fit)-velocity)
        return min(self.model.actions, key=mistake)


class Challenge:
    guards, table = {}, {}
    def __init__(self, model, commands, fallback, seed, probe):
        self.model, self.fallback, self.probe = model, fallback, probe
        self.representation = self
        self.travel = Uniform(model.actions, fallback, seed)
        effects = model.fit[-len(commands):]
        ranked = sorted(model.actions, key=lambda command:effects[commands.index(command)])
        self.excursions = (ranked[0], ranked[-1])

    def start(self, observation):
        x, _, ready = self.model.read(observation[0])
        return x, ready, 0

    def advance(self, state, command, observation):
        x, _, ready = self.model.read(observation[0], state[1], state[0]+self.model.shift*state[1])
        return x, ready, state[2]+int(state[1])

    def action(self, state, _remaining, abort=False):
        if abort:
            return self.fallback
        _, ready, age = state
        if not ready:
            return self.travel.action((), _remaining)
        if age == 0 and self.probe:
            return self.model.commit
        return self.excursions[(age//2)%len(self.excursions)]


def check_commitment(world, reader, model, commands, fallback, seed):
    result = []
    for probe in (False, True):
        checks = []
        for index in range(6):
            actor = DeadlineController(Challenge(model, commands, fallback, f'{seed}:challenge:{index}', probe))
            data, _ = record(world, reader, actor)
            markers = np.flatnonzero(data[:, 2]//model.radix-data[:, 0]//model.radix >= model.threshold)
            if not len(markers):
                continue
            path = data[markers[0]+1:markers[0]+8]
            checks.append(len(path) == 7 and all(before == after for before, _, after in path))
        result.append((len(checks), sum(checks)))
    return tuple(result)


def certify(world, reader, candidate, reference, capability, seed):
    proposal = (0., 'numeric-feedback', ((('numeric-feedback',), ()),))
    with patch.object(admission.admission, 'control', return_value=candidate):
        _, audit = admission.short_admission(world, reader, reference, capability, proposal, world.baseline,
                                          lambda _:world.raw, seed, reset=authenticated_reset)
    admission.verify_admission(audit, capability, world.baseline, world.interface.horizon+1, seed)
    return audit['status'], audit.get('certified_gain', 0.)


def case(identity, gate_evidence):
    family, law, draw = identity
    seed = f'disclosed-checked-numeric-feedback:{family}:{law}:{draw}'
    world = tasks.Episodes(family, law, 0, seed)
    try:
        capability = world.pressure_capability()
        fallback = tasks.reference(world).fallback
        commands = tuple(action for action in capability.allowed_commands if action != fallback)
        reader = CheckedTrials(EvidenceEpisodes(world, world.read_before_action))
        actor = DeadlineController(Uniform(commands, fallback, f'{seed}:uniform'))
        sampled = [record(world, reader, actor) for _ in range(DISCOVERY)]
        paths, payoffs = map(tuple, zip(*sampled, strict=True))
        description = encoding(paths, commands, gate_evidence)
        if description is None:
            return dict(identity=identity, selected=None, charges=world.spent)
        model = dynamics(paths, commands, description)
        if model is None:
            return dict(identity=identity, selected=None, charges=world.spent)
        check = check_commitment(world, reader, model, commands, fallback, seed)
        if check[0][0] != 6 or check[1][0] != 6 or check[0][1] > 1 or check[1][1] < 5:
            return dict(identity=identity, selection=description, challenge=check, charges=world.spent, selected=None)
        make = partial(Feedback, model, commands, fallback=fallback)
        search = []
        for target in model.targets:
            candidate = DeadlineController(make(target))
            outcomes = [record(world, reader, candidate)[1] for _ in range(SEARCH_TRIALS)]
            search.append((mean(outcomes), target))
        value, target = max(search)
        scores = []
        certification = ()
        if value > world.baseline:
            candidate = DeadlineController(make(target))
            certification = certify(world, reader, candidate, DeadlineController(tasks.reference(world)), capability,
                                    f'{seed}:certificate')
            assessment = tasks.Episodes(family, law, 0, f'{seed}:fresh')
            try:
                other = CheckedTrials(EvidenceEpisodes(assessment, assessment.read_before_action))
                scores = [record(assessment, other, candidate)[1] for _ in range(ASSESS)]
            finally:
                assessment.close()
        return dict(identity=identity, selection=description, charges=world.spent, uniform_success=sum(v > world.baseline for v in payoffs),
                    targets=search, winner=target, fit=value, raw_oracle=None if not scores else (mean(scores)-world.baseline)/(world.task.ceiling-world.baseline),
                    assessed=len(scores), observed_losses=sum(v < world.baseline for v in scores),
                    challenge=check, certification=certification)
    finally:
        world.close()


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output', required=True, type=Path)
    parser.add_argument('--gate-evidence', choices=tuple(DRAWS), default='event')
    args = parser.parse_args()
    cases = list(product((tasks.WELD,), LAWS[args.gate_evidence], DRAWS[args.gate_evidence]))
    with ProcessPoolExecutor(max_workers=3) as pool, args.output.open('w', encoding='utf-8') as output:
        for row in pool.map(partial(case, gate_evidence=args.gate_evidence), cases):
            print(json.dumps(row, sort_keys=True), file=output)
