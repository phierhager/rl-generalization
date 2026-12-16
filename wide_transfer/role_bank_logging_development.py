"""Measure complete logging support of certified policies in disclosed role banks."""

import argparse
from concurrent.futures import ProcessPoolExecutor
from fractions import Fraction
from itertools import product
from pathlib import Path
from statistics import mean
from unittest.mock import patch

from confirmatory.study import write_csv
from wide_transfer import contextual_logging_power as logging
from wide_transfer import public_ordered_composition as composition
from wide_transfer import public_role_alignment_development as alignment
from wide_transfer import public_partial_roles_development as rare
from wide_transfer.decision_guard import EvidenceEpisodes
from wide_transfer.reset_receipt_development import authenticated_reset
from wide_transfer.transport_learner import CheckedTrials


LAWS = 'stationary', 'dynamics', 'objective', 'observation', 'actions'
RESETS = 12


def predictions(actor, trial):
    state = actor.representation.start(trial.observation)
    commands = []
    for remaining, action, result in trial.trace:
        commands.append(actor.action(state, remaining))
        state = actor.representation.advance(state, action, result.observation)
    return tuple(commands)


def support(design, family, law, seed, selected, bank):
    world = design.Episodes(family, law, 0, f'{seed}:independent-support')
    try:
        reference, floor = design.reference(world), world.baseline
        mode = world.pressure_capability().catalogue.ordinary
        checked = CheckedTrials(EvidenceEpisodes(world, world.read_before_action))
        finalists = [composition.restore(reference, world.interface.horizon, rules, evidence=True) for rules in bank]
        candidate = composition.restore(reference, world.interface.horizon, selected, evidence=True)
        outcomes = []
        for _ in range(RESETS):
            trial, raw, _, verified = authenticated_reset(world, checked, candidate, mode, floor, lambda _: world.raw)
            if not verified:
                raise ValueError('support outcomes require contemporaneous authenticated resets')
            path = tuple(action for _, action, _ in trial.trace)
            candidate_commands = [predictions(actor, trial) for actor in finalists]
            if path not in candidate_commands:
                raise ValueError('an audited policy must match the path it generated')
            gain = (raw - floor) / (design.ceiling(family, law) - floor)
            masses = tuple(float(logging.mass(path, candidate_commands, weight))
                           for weight in (Fraction(0), Fraction(1), Fraction(1, 2)))
            outcomes.append((gain, *masses))
        return outcomes
    finally:
        world.close()


def compare(identity):
    sparse, group, law, draw = identity
    if group == 'spin':
        design = alignment.engineering.spin
        family = design.NAME
    else:
        design = alignment.linkage
        family = design.tasks.LINKAGE
    seed = f'disclosed-contextual-bank-support:{family}:{law}:{draw}'
    saved, select = [], composition.select

    def capture(trials, reference, bank):
        saved.extend(bank)
        return select(trials, reference, bank)

    native = design.Episodes

    def episodes(task, regime, switch, key):
        world = native(task, regime, switch, key)
        return rare.RareReadings(world, f'{key}:rare-bank') if sparse else world

    with patch.object(design, 'Episodes', episodes):
        with patch.object(composition, 'select', capture):
            selected, result = alignment.fit(design, family, law, seed)
        summary = dict(family=family, law=law, draw=draw, bank=len(saved), status=result['status'], sparse=sparse)
        if not selected:
            return [summary]
        trials = support(design, family, law, seed, selected, saved)
    rows = []
    for index, name in enumerate(('uniform_policy', 'uniform_branch', 'half_branch'), 1):
        rows.append(dict(summary, logger=name, resets=len(trials),
                         matching_probability=mean(row[index] for row in trials),
                         min_matching_probability=min(row[index] for row in trials),
                         second_moment=mean(row[0] ** 2 / row[index] for row in trials)))
    return rows


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output', type=Path, required=True)
    parser.add_argument('--workers', type=int, default=3)
    parser.add_argument('--sparse', action='store_true')
    args = parser.parse_args()
    group = ('spin',) if args.sparse else ('spin', 'linkage')
    draws = range(2086400, 2086408) if args.sparse else range(2086300, 2086308)
    roster = product((args.sparse,), group, LAWS, draws)
    with ProcessPoolExecutor(max_workers=args.workers) as pool:
        write_csv(args.output, [row for case in pool.map(compare, roster) for row in case])
