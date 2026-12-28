"""Discover sparse decision times and learn complete programs from terminal feedback."""

import argparse
from functools import cache
from itertools import combinations, product
from pathlib import Path
from random import Random
from statistics import mean
from unittest.mock import patch

import numpy as np

from confirmatory.study import write_csv
from wide_transfer import evidence_priority_transfer_external as disclosed
from wide_transfer import evidence_selected_control as evidence
from wide_transfer.envelope_learner import DeadlineController


PASSIVE, ASSESS = 16, 24
TRAIN_SIZES = 24, 48, 96
MAIN, INTERACTION, REPLAY = 'additive_return', 'paired_return', 'best_complete_replay'
ARMS = MAIN, INTERACTION, REPLAY
RIDGE = 4.


def pulse_slots(words):
    changed = {age for age, (before, after) in enumerate(zip(words, words[1:]), start=1) if before != after}
    return tuple(age for age in sorted(changed) if age + 1 in changed and age - 1 not in changed and age + 2 not in changed)


def infer_opportunities(paths, required=PASSIVE):
    if len(paths) != required or len({len(path) for path in paths}) != 1:
        return ()
    timings = {pulse_slots(path) for path in paths}
    if len(timings) != 1:
        return ()
    schedule, = timings
    return schedule if 3 <= len(schedule) <= 8 else ()


class Schedule:
    guards, table = {}, {}

    def __init__(self, reference, schedule, default, contexts=None):
        self.reference, self.representation, self.fallback = reference, self, reference.fallback
        self.schedule = dict(zip(schedule, range(len(schedule)), strict=True))
        self.default, self.contexts = default, contexts or {}

    @staticmethod
    def word(observation):
        return observation[0] if isinstance(observation, tuple) else observation

    def start(self, observation):
        word = self.word(observation)
        return 0, word, False, self.contexts.get(word, self.default), self.reference.representation.start(observation)

    def advance(self, state, action, observation):
        age, word, _, program, reference = state
        next_word = self.word(observation)
        intermediate = self.reference.representation.advance(reference, action, observation)
        return age + 1, next_word, next_word != word, program, intermediate

    def action(self, state, remaining, abort=False):
        age, _, changed, program, reference = state
        if abort:
            return self.fallback
        if program is not None and changed and age in self.schedule:
            return program[self.schedule[age]]
        return self.reference.action(reference, remaining)


@cache
def tapes(commands, slots):
    return np.asarray(list(product(commands, repeat=slots)))


def features(programs, commands, pairwise):
    contrast = (programs[..., None] == np.asarray(commands[:-1])).astype(float) - 1 / len(commands)
    matrices = [contrast.reshape(len(programs), -1)]
    if pairwise:
        for left, right in combinations(range(programs.shape[1]), 2):
            effect = contrast[:, left, :, None] * contrast[:, right, None, :]
            matrices.append(effect.reshape(len(programs), -1))
    return np.hstack(matrices)


@cache
def tape_features(commands, slots, pairwise):
    return features(tapes(commands, slots), commands, pairwise)


def regress(data, commands, pairwise):
    words, paths, returns = zip(*data, strict=True)
    possibilities = sorted(set(words))
    paths, labels, y = np.asarray(paths), np.asarray(words), np.asarray(returns)
    contextual = np.asarray([labels == label for label in possibilities], dtype=float).T
    ordinary = features(paths, commands, pairwise)
    linear = features(paths, commands, False)
    interactions = (contextual[..., None] * linear[:, None, :]).reshape(len(paths), -1)
    x = np.column_stack((ordinary, contextual, interactions / 2))
    response = y - y.mean()
    coefficients = np.linalg.solve(x.T @ x + RIDGE * np.eye(x.shape[1]), x.T @ response)
    bank = tapes(commands, paths.shape[1])
    main = tape_features(commands, paths.shape[1], pairwise) @ coefficients[:ordinary.shape[1]]
    local = coefficients[ordinary.shape[1] + len(possibilities):].reshape(len(possibilities), -1)
    specific = tape_features(commands, paths.shape[1], False) @ local.T / 2
    return {word: tuple(map(int, bank[np.argmax(main + specific[:, i])])) for i, word in enumerate(possibilities)}


def fit(data, commands, arm):
    best = {}
    for word, program, score in data:
        if word not in best or (score, program) > best[word]:
            best[word] = score, program
    if arm == REPLAY:
        return {word: option[1] for word, option in best.items() if option[0] > 0.}
    return regress(data, commands, arm == INTERACTION)


def trials(world, count):
    deadline = world.spent + count * (world.interface.horizon + 1)
    return evidence.Trials(world, world.pressure_capability(), deadline, world.baseline, lambda _: world.raw)


def assessment(design, family, law, seed, schedule, contexts):
    world = design.Episodes(family, law, 0, f'{seed}:evaluation')
    try:
        with patch.object(world, 'discovery_scope', True):
            offered = trials(world, ASSESS)
            actor = Schedule(design.reference(world), schedule, None, contexts)
            measured = offered.gather(DeadlineController(actor), ASSESS, 'independent_slot_policy')
        gain = mean((score - world.baseline) / (design.ceiling(family, law) - world.baseline)
                    for _, score in measured) if len(measured) == ASSESS else 0.
        return gain, not offered.clean
    finally:
        world.close()


def evaluate(design, family, law, seed):
    world = design.Episodes(family, law, 0, f'{seed}:discovery')
    outcomes = []
    try:
        with patch.object(world, 'discovery_scope', True):
            source = trials(world, PASSIVE + max(TRAIN_SIZES))
            reference = design.reference(world)
            neutral = source.gather(DeadlineController(reference), PASSIVE, 'slot_reference_preview')
            paths = [evidence.words_and_commands(trial)[0] for trial, _ in neutral]
            schedule = infer_opportunities(paths)
            passive = {action for trial, _ in neutral for _, action, _ in trial.trace}
            commands = tuple(sorted(set(world.pressure_capability().allowed_commands) - passive - {reference.fallback}))
            if not schedule or len(commands) != 3:
                return dict(stage='unresolved_slots', slots=schedule, commands=commands, clean=source.clean), outcomes
            rng = Random(f'{seed}:slot-assignment')
            data, edited = [], 0
            for index in range(1, max(TRAIN_SIZES) + 1):
                program = tuple(rng.choice(commands) for _ in schedule)
                actor = Schedule(reference, schedule, program)
                sample = source.sample(DeadlineController(actor), 'randomized_complete_commitments')
                if sample is None:
                    break
                trial, payout = sample
                executed = tuple(action for t, (_, action, _) in enumerate(trial.trace) if t in actor.schedule)
                if executed != program:
                    edited += 1
                    continue
                data.append((trial.observation[0], program, (payout - world.baseline) / (1 - world.baseline)))
                if index not in TRAIN_SIZES or len(data) < 12:
                    continue
                fitted = {(word, tape) for word, tape, _ in data}
                seen = {tape for _, tape in fitted}
                for arm in ARMS:
                    contexts = fit(data, commands, arm)
                    gain, failed = assessment(design, family, law, seed, schedule, contexts)
                    outcomes.append(dict(arm=arm, fit_trials=index, complete_assignments=len(data), gain=gain,
                                         charge=world.spent, assessment_failed=failed, contexts=len(contexts),
                                         novel_bindings=sum(item not in fitted for item in contexts.items()),
                                         novel_programs=sum(tape not in seen for tape in contexts.values())))
            return dict(stage='complete' if source.clean else 'scope_failure', slots=schedule, commands=commands,
                        edited=edited, fitting_gain=mean(d[2] for d in data) if data else 0.), outcomes
    finally:
        world.close()


if __name__ == '__main__':
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument('--first-draw', type=int, required=True)
    cli.add_argument('--draws', type=int, default=8)
    cli.add_argument('--law', nargs='+', default=('stationary', 'objective', 'dynamics', 'observation', 'actions'))
    cli.add_argument('--family', nargs='+', default=(disclosed.tasks.NATIVE, disclosed.tasks.FLIGHT, disclosed.tasks.PACKETS))
    cli.add_argument('--output', type=Path, required=True)
    options = cli.parse_args()
    rows = []
    for draw, family, law in product(range(options.first_draw, options.first_draw + options.draws), options.family, options.law):
        stage, outcomes = evaluate(disclosed, family, law, f'disclosed-commitment-slots:{draw}')
        if not outcomes:
            outcomes = [dict(arm=None, gain=0., fit_trials=0)]
        rows.extend(dict(draw=draw, family=family, law=law, **stage, **outcome) for outcome in outcomes)
    write_csv(options.output, rows)
