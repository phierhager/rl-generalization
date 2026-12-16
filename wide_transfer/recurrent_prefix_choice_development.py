"""Test whether a shared public prefix can identify which complete option to use."""

import argparse
from collections import Counter, defaultdict
from concurrent.futures import ProcessPoolExecutor
from dataclasses import dataclass
from itertools import product
from pathlib import Path
from random import Random
from statistics import mean

from confirmatory.study import write_csv
from wide_transfer import recurrent_option_panel, recurrent_screen_panel, recurrent_service_panel
from wide_transfer.absolute_lease_audit import Observation, certify
from wide_transfer.envelope_learner import DeadlineController
from wide_transfer.guarded_transfer import OPERATIONAL
from wide_transfer.recurrent_option_development import AUDIT_LIMIT, LEASE
from wide_transfer.recurrent_option_learning import REFERENCE_RESETS, checked_reset, discover
from wide_transfer.scope_monitor_evaluation import LAWS
from wide_transfer.transport_learner import CheckedTrials


PANELS = dict(reactor_recycle=recurrent_option_panel, latent_mosaic=recurrent_option_panel,
              phase_buffer=recurrent_service_panel, acoustic_array=recurrent_service_panel,
              chromatographic_cut=recurrent_screen_panel, intermittent_checkpoint=recurrent_screen_panel)
DRAWS = range(1848720, 1848732)
ROUNDS, FOLD_MIN, ASSESS_RESETS = 36, 3, 64
MIN_SPLIT_GAIN = .025
ARMS = 'pooled', 'public_prefix'


@dataclass(frozen=True)
class Choice:
    otherwise: tuple
    when: tuple = ()
    test: tuple | None = None

    def select(self, prefix):
        return self.when if self.test is not None and prefix[self.test[0]] == self.test[1] else self.otherwise


class Continuation:
    """Take one shared reference step, then finish with one fixed command program."""

    guards, table = {}, {}

    def __init__(self, reference, choice):
        self.reference, self.choice = reference, choice
        self.representation, self.fallback = self, reference.fallback

    def start(self, observation):
        return self.reference.representation.start(observation), 0, (observation,), ()

    def advance(self, context, action, observation):
        reference, age, prefix, program = context
        if age == 0:
            prefix = (*prefix, observation)
            program = self.choice.select(prefix)
        updated = self.reference.representation.advance(reference, action, observation)
        return updated, age+1, prefix, program

    def action(self, context, remaining, abort=False):
        reference, age, _, program = context
        if abort:
            return self.fallback
        if program:
            return program[(age-1) % len(program)]
        return self.reference.action(reference, remaining)


@dataclass(frozen=True)
class Outcome:
    prefix: tuple
    program: tuple
    payout: float


def data(world, reference, choice, mode):
    actor = DeadlineController(Continuation(reference, choice))
    trial, raw, charge, verified = checked_reset(world, CheckedTrials(world), actor, mode, world.baseline,
                                                 lambda _: world.raw)
    if not trial.trace or trial.trace[0][2].done:
        raise ValueError('the shared reference path must reach the first selection decision')
    prefix = trial.observation, trial.trace[0][2].observation
    return Outcome(prefix, choice.select(prefix), raw), charge, verified


def evidence(outcomes, test=None):
    groups = defaultdict(list)
    counts = Counter()
    for row in outcomes:
        branch = test is not None and row.prefix[test[0]] == test[1]
        groups[branch, row.program].append(row.payout)
        counts[branch] += 1
    return groups, counts


def usable(payouts, floor):
    return len(payouts) >= FOLD_MIN and min(payouts) >= floor


def contrast(outcomes, choice, pooled, floor):
    groups, counts = evidence(outcomes, choice.test)
    improvement = 0.
    for branch, program in ((False, choice.otherwise), (True, choice.when)):
        if program == pooled:
            continue
        candidate, control = groups[branch, program], groups[branch, pooled]
        if not usable(candidate, floor) or len(control) < FOLD_MIN:
            return None
        improvement += counts[branch] * (mean(candidate)-mean(control)) / len(outcomes)
    return improvement


def choose(training, validation, programs, floor, width):
    pooled_groups, _ = evidence(training)
    allowed = [program for program in programs if usable(pooled_groups[False, program], floor)]
    pooled = max(allowed, key=lambda program: mean(pooled_groups[False, program]), default=())
    features = sorted({(time, token) for trial in training for time, token in enumerate(trial.prefix)})
    best, gain = Choice(pooled), 0.
    for test in features:
        groups, _ = evidence(training, test)
        chosen = [max((program for program in programs if usable(groups[branch, program], floor)),
                      key=lambda program: mean(groups[branch, program]), default=pooled) for branch in (False, True)]
        if chosen[0] == chosen[1]:
            continue
        trial = Choice(chosen[0], chosen[1], test)
        margin = contrast(training, trial, pooled, floor)
        if margin is not None and margin > gain:
            best, gain = trial, margin
    confirm = None if best.test is None else contrast(validation, best, pooled, floor)
    selected = best if confirm is not None and confirm >= MIN_SPLIT_GAIN*width else Choice(pooled)
    return Choice(pooled), selected, best, gain, confirm


def source(panel, family, law, seed, programs, reference, ordinary):
    bank = list(programs)
    ordering = Random(f'prefix-choice-bank:{seed}')
    folds, charge = ([], []), 0
    for number in range(ROUNDS):
        ordering.shuffle(bank)
        for index, program in enumerate(bank):
            world = panel.Episodes(family, law, 0, f'prefix-choice-probe:{seed}:{number}:{index}')
            try:
                outcome, spent, verified = data(world, reference, Choice(program), ordinary)
            finally:
                world.close()
            if not verified:
                raise ValueError('each randomized continuation needs an authenticated ordinary reset')
            folds[number % 2].append(outcome)
            charge += spent
    return folds, charge


def audit(panel, family, law, seed, choice, reference, catalogue, floor, cap):
    if choice == Choice(()):
        return 'reference', False, 0
    world = panel.Episodes(family, law, 0, f'prefix-choice-audit:{seed}')
    try:
        def collect(mode, _phase, _index):
            outcome, interactions, verified = data(world, reference, choice, mode)
            return Observation(outcome.payout, interactions, verified)

        report = certify(catalogue, collect, baseline=floor, episode_cap=cap, remaining=AUDIT_LIMIT,
                         lease=LEASE, seed=seed, ordinary_reserve=REFERENCE_RESETS)
        return report.status, report.approved, report.interactions
    finally:
        world.close()


def score(panel, family, law, seed, choice, reference, catalogue):
    values = []
    for draw in range(ASSESS_RESETS):
        world = panel.Episodes(family, law, 0, f'prefix-choice-score:{seed}:{draw}')
        try:
            outcome, _, verified = data(world, reference, choice, catalogue.ordinary)
            if not verified:
                raise ValueError('each fresh assessment needs an authenticated ordinary reset')
            values.append(outcome.payout)
        finally:
            world.close()
    return values


def case(identity):
    family, law, draw = identity
    panel = PANELS[family]
    seed = f'{family}:{law}:{draw}'
    world = panel.Episodes(family, law, 0, f'prefix-choice-discover:{seed}')
    try:
        capability = world.pressure_capability()
        catalogue, floor, cap = capability.catalogue, world.baseline, world.interface.horizon+1
        width = panel.ceiling(family, law)-floor
        reference = DeadlineController(panel.reference(world))
        _, actions = discover(world, reference, capability, REFERENCE_RESETS*cap, floor, lambda _: world.raw)
        discovery_charge = world.spent
    finally:
        world.close()
    programs = ((), *((action,) for action in actions), *((a, b) for a, b in product(actions, repeat=2) if a != b))
    (training, validation), source_charge = source(panel, family, law, seed, programs, reference, catalogue.ordinary)
    pooled, selected, nomination, training_gain, validation_gain = choose(training, validation, programs, floor, width)
    assessed = {}
    rows = []
    for arm, choice in zip(ARMS, (pooled, selected), strict=True):
        if choice not in assessed:
            status, approved, audit_charge = audit(panel, family, law, seed, choice, reference, catalogue, floor, cap)
            values = score(panel, family, law, seed, choice, reference, catalogue)
            assessed[choice] = (status, approved, audit_charge, values)
        status, approved, audit_charge, values = assessed[choice]
        gain = OPERATIONAL*(mean(values)-floor)/width
        rows.append(dict(family=family, law=law, draw=draw, arm=arm, test=choice.test, otherwise=choice.otherwise,
                         when=choice.when, nomination=nomination.test, programs=len(programs), source_charge=source_charge,
                         discovery_charge=discovery_charge, training_gain=training_gain/width,
                         validation_gain=None if validation_gain is None else validation_gain/width,
                         status=status, audit_charge=audit_charge, gain=gain, certified_gain=gain if approved else 0.,
                         raw_losses=sum(value < floor for value in values), assessed=len(values)))
    return rows


def report(output, workers):
    tasks = product(PANELS, LAWS, DRAWS)
    with ProcessPoolExecutor(max_workers=workers) as pool:
        rows = [row for result in pool.map(case, tasks, chunksize=2) for row in result]
    write_csv(output, rows)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output', type=Path, required=True)
    parser.add_argument('--workers', type=int, default=4)
    report(**vars(parser.parse_args()))
