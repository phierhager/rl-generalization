"""Test terminal reward learning with a checked local motion model."""

import argparse
from concurrent.futures import ProcessPoolExecutor
from itertools import product
from pathlib import Path
from random import Random
from unittest.mock import patch

import numpy as np

from confirmatory.study import write_csv
from wide_transfer import aggregate_fragment_credit as fragments
from wide_transfer import cyclic_motion as periods
from wide_transfer import evidence_selected_control as discovery
from wide_transfer import packed_motion_recoding as packing
from wide_transfer import public_rooted_role_external as design
from wide_transfer import public_spin_structure_engineering as engineering
from wide_transfer import readout_decision_selection as admission
from wide_transfer import trailer_coordinate_development as coordinate


TAG = 'compiled_local_capture_feedback'
STEPS = 4
OFFSETS = (-2., -1.55, -1.15, -.75, .75, 1.15, 1.55, 2.)
TRAIN, CHECK = 64, 20
OPTIONS = (fragments.REFERENCE, *((0, index) for index in range(1, len(OFFSETS) + 1)))


class Feedback:
    def __init__(self, parameters):
        radix, seam, center, scale, fit, self.commands, reference_state, self.axis, *encoding = parameters
        self.coordinate = packing.Chart(radix, seam, packing.Affine(*encoding) if encoding else packing.Affine())
        self.center, self.scale = np.asarray(center), np.asarray(scale)
        drift = np.asarray(fit[:2]).T
        offsets = np.asarray(fit[2:])
        candidates = np.asarray(list(product(range(len(offsets)), repeat=STEPS)))
        states = np.zeros((len(candidates), 2))
        matrices, increments = [], []
        advance = np.eye(2)
        for step in candidates.T:
            advance = drift @ advance
            states = states @ drift.T + offsets[step]
            matrices.append(advance)
            increments.append(states.copy())
        self.advance, self.increments = np.stack(matrices), np.stack(increments)
        self.first = candidates[:, 0]
        self.targets = np.repeat(np.asarray(reference_state)[None, :], len(OFFSETS), axis=0)
        self.targets[:, self.axis] += OFFSETS
        self.weights = np.ones(2)
        self.weights[self.axis] = 3.

    def state(self, reading):
        return (self.coordinate.decode(np.asarray(reading)) - self.center) / self.scale

    def candidate(self, state, goal, latch):
        target = self.targets[goal - 1]
        gap = np.abs(state - target)
        if gap[self.axis] <= .20 and gap[1 - self.axis] <= .30:
            return latch
        rolled = self.advance @ state
        differences = rolled[:, None, :] + self.increments - target
        losses = (np.square(differences) @ self.weights).mean(axis=0)
        return self.commands[self.first[np.argmin(losses)]]


class Controller:
    guards, table = {}, {}

    def __init__(self, reference, plan, model, policies, evidence, seed=None):
        self.reference, self.representation, self.fallback = reference, self, reference.fallback
        self.plan, self.feedback, self.choices = plan, Feedback(model), dict(policies)
        self.offers = dict(enumerate((*self.feedback.commands, plan.latch)))
        self.evidence = evidence
        self.random = Random(seed) if seed is not None else None
        self.assignments = []

    def read(self, observation):
        return observation[0] if self.evidence else observation

    def select(self, reading):
        target = self.choices.get(reading, fragments.REFERENCE)
        if self.random is not None and reading in self.plan.cues:
            target = self.random.choice(OPTIONS)
            self.assignments.append((reading, target))
        return target[1]

    def start(self, observation):
        word = self.read(observation)
        self.assignments.clear()
        return 0, self.reference.representation.start(word), word, self.select(word)

    def advance(self, context, action, observation):
        time, baseline, _, target = context
        word = self.read(observation)
        return (time + 1, self.reference.representation.advance(baseline, action, word), word,
                self.select(word) if (time + 1) % self.plan.period == 0 else target)

    def action(self, context, remaining, abort=False):
        if abort:
            return self.fallback
        time, baseline, word, target = context
        if time % self.plan.period == 0 or not target or word in (*self.plan.cues, self.plan.settled):
            return self.reference.action(baseline, remaining)
        state = self.feedback.state(word)
        if np.max(np.abs(state)) > 4.:
            return self.reference.action(baseline, remaining)
        return self.feedback.candidate(state, target, self.plan.latch)


def restore(reference, _horizon, rules, *, evidence=False):
    boundary, parameters, bindings = rules[0][0][2]
    return discovery.base.DeadlineController(Controller(reference, periods.Calendar(*boundary), parameters, bindings, evidence))


def model(identity, *, affine=False):
    plan, logs, commands, charged = coordinate.recorded((*identity, True))
    return plan, fit_motion(plan, logs, commands, affine=affine) if plan else None, charged


def fit_motion(plan, logs, commands, *, affine):
    active = tuple(command for command in commands if command != plan.latch)
    folds = [{h: coordinate.blocks(logs[fold::3], plan, active, h) for h in coordinate.HORIZONS} for fold in range(3)]
    if min(len(fold[8][0]) for fold in folds) < 32:
        return None
    if affine:
        decoder = packing.select(folds, active, plan.cues, plan.settled)
    else:
        base = coordinate.search(folds, active)
        decoder = packing.Chart(base.radix, base.seam) if base else None
    if not decoder:
        return None
    combined = tuple(np.concatenate((folds[0][1][i], folds[1][1][i])) for i in range(3))
    effect = coordinate.fit(decoder, combined, len(active))
    if effect is None:
        return None
    predicted, _, persistence = coordinate.diagnose(decoder, effect, folds[2][8], len(active))
    if predicted > .10 * persistence:
        return None
    at_start = [words[age] for words, _ in logs for age in range(1, len(words), plan.period)]
    initial = (np.median(decoder.decode(np.asarray(at_start)), axis=0) - effect.center) / effect.scale
    direct = effect.coefficients[2:] - effect.coefficients[2:].mean(axis=0)
    axis = int(np.argmin(np.linalg.norm(direct, axis=0)))
    radix, seam, encoding = decoder.specification()
    parameters = (radix, seam, tuple(effect.center.tolist()), tuple(effect.scale.tolist()),
                  tuple(map(tuple, effect.coefficients.tolist())), active, tuple(initial.tolist()), axis)
    return (*parameters, *encoding) if decoder.encoding.modulus else parameters


def learn_goals(trials, reference, plan, parameters, seed, *, pooled=True):
    cohort, gains = [], []
    policy = Controller(reference, plan, parameters, (), True, seed=f'{seed}:assignment')
    actor = discovery.base.DeadlineController(policy)
    blocks = (trials.span - 2) // plan.period
    for _ in range(TRAIN + CHECK):
        incident = trials.sample(actor, 'feedback_goal_credit')
        if incident is None or len(policy.assignments) != blocks:
            return {}
        cohort.append(tuple(policy.assignments))
        gains.append((incident[1] - trials.floor) / (1. - trials.floor))
    candidates = {}
    comparisons = (('pooled', False), ('cue', True)) if pooled else (('cue', True),)
    for key, contextual in comparisons:
        policy, error = fragments.fit(cohort, gains, plan, OPTIONS, contextual=contextual, training=TRAIN)
        boundary, assignments = policy[0][0][2]
        candidates[key] = (((TAG, key, (boundary, parameters, assignments)), ()),), error
    return candidates


def score_goals(family, law, seed, plan, parameters, charged):
    world = design.Episodes(family, law, 0, f'{seed}:goals')
    try:
        cap, reference = world.pressure_capability(), design.reference(world)
        trials = discovery.Trials(world, cap, engineering.MAX_FIT - charged, world.baseline, lambda _: world.raw)
        with patch.object(world, 'discovery_scope', True):
            candidates = learn_goals(trials, reference, plan, parameters, seed)
        return candidates, charged + world.spent
    finally:
        world.close()


def case(identity, *, affine=False):
    family, law, draw = identity
    seed = f'disclosed-trailer-feedback-credit:{family}:{draw}'
    plan, parameters, spent = model(identity, affine=affine)
    candidates, total = score_goals(family, law, seed, plan, parameters, spent) if parameters else ({}, spent)
    rows = []
    for arm in ('pooled', 'cue'):
        rules, error = candidates.get(arm, ((), None))
        with patch.object(admission, 'restore', restore), patch.object(admission.pressure, 'RESET_REPEATS', 16):
            result = admission.admit_and_assess(design, family, law, seed, rules, total)
        row = dict(family=family, law=law, draw=draw, arm=arm, calendar=bool(plan), validated=bool(parameters),
                   credit_error=error, approval=result['audit']['status'], offered=result['offered'],
                   raw_losses=result['losses'], fitting=total, charged=result['charged'])
        if affine:
            radix, modulus = (parameters[0], packing.Affine(*parameters[8:]).modulus) if parameters else (None, None)
            row.update(radix=radix, modulus=modulus)
        rows.append(row)
    return rows


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output', type=Path, required=True)
    parser.add_argument('--workers', type=int, default=3)
    parser.add_argument('--smoke', action='store_true')
    args = parser.parse_args()
    roster = product((design.tasks.TRAILER,), engineering.ORDINARY if args.smoke else (*engineering.ORDINARY, *engineering.ADVERSE),
                     range(2089640, 2089642) if args.smoke else range(2089650, 2089666))
    with ProcessPoolExecutor(max_workers=args.workers) as pool:
        write_csv(args.output, [row for cases in pool.map(case, roster, chunksize=2) for row in cases])
