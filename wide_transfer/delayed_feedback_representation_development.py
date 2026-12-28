"""Infer action delay in an opaque readout and test the resulting decision representation."""

import argparse
from collections import Counter, defaultdict
from concurrent.futures import ProcessPoolExecutor
from functools import partial
from itertools import product
from math import log
from pathlib import Path
from statistics import mean
from unittest.mock import patch

import numpy as np

from confirmatory.study import write_csv
from wide_transfer import evidence_priority_transfer_external as faults
from wide_transfer import evidence_selected_control as evidence
from wide_transfer import public_cue_transfer_external_panel as telegraph
from wide_transfer import variable_commitment_transfer_external as disclosed
from wide_transfer.envelope_learner import DeadlineController
from wide_transfer.interventional_motion import Uniform
from wide_transfer.panel import REGIMES
from wide_transfer.scope_monitor_tasks import KEEP


RESET_FIT, RESET_CHECK, ASSESS = 64, 16, 32
DELAYS = range(5)
ARMS = 'current_reading', 'inferred_actuation_delay'
PANELS = {disclosed.tasks.BALANCE: disclosed, faults.tasks.FAULTS: faults, telegraph.tasks.TELEGRAPH: telegraph}


def transition_rows(episodes, delay):
    for words, commands, _ in episodes:
        for age in range(max(DELAYS), len(commands) - 1):
            yield words[age], commands[age - delay], words[age + 1]


def transition_map(rows, support):
    counted = defaultdict(Counter)
    for word, action, next_word in rows:
        counted[word, action][next_word] += 1
    return {key: values for key, values in counted.items() if values.total() >= support}


def predict_score(samples, learned, categories):
    logs, guesses = [], []
    for word, action, current in samples:
        counts = learned.get((word, action), Counter())
        logs.append(log((counts[current] + 1. / categories) / (counts.total() + 1.)))
        guesses.append(bool(counts) and modal(counts) == current)
    return mean(logs), mean(guesses)


def modal(counts):
    return min(counts, key=lambda word: (-counts[word], word))


def current_state(word, actions, transitions):
    for action in actions:
        word = transitions.get((word, action), word)
    return word


def make_policy(words, commands, learned, episodes, delay):
    states = {word: index for index, word in enumerate(words)}
    actions = {action: index for index, action in enumerate(commands)}
    word_count = len(states)
    action_count = len(actions)
    size = word_count * action_count + word_count + action_count + 1
    successors = {key: modal(values) for key, values in learned.items()}
    design = np.zeros((len(episodes), size))
    design[:, 0] = 1
    for index, (reading, pressed, _) in enumerate(episodes):
        for age, command in enumerate(pressed):
            if command not in actions or reading[age] not in states:
                continue
            state = current_state(reading[age], pressed[max(0, age-delay):age], successors)
            following = successors.get((state, command), state)
            a, s = actions[command], states[state]
            design[index, [1 + a, 1 + action_count + states[following],
                           1 + action_count + word_count + s * action_count + a]] += 1. / len(pressed)
    # Complete episodes provide independent return observations for the ridge fit.
    penalty = .005 * np.eye(size)
    penalty[0, 0] = 0.
    coefficients = np.linalg.solve(design.T @ design + penalty,
                                   design.T @ np.asarray([gain for _, _, gain in episodes]))
    policy = {}
    for state, s in states.items():
        def value(command):
            a = actions[command]
            following = successors.get((state, command), state)
            return (coefficients[1 + a] + coefficients[1 + action_count + states[following]]
                    + coefficients[1 + action_count + word_count + s * action_count + a])
        policy[state] = max(commands, key=value)
    return policy, successors


class Actor:
    guards, table = {}, {}

    def __init__(self, fallback, delay, policy, transitions):
        self.fallback, self.delay, self.policy, self.transitions = fallback, delay, policy, transitions
        self.representation = self

    def start(self, observation):
        return telegraph.unwrap(observation), ()

    def advance(self, state, command, observation):
        recent = (*state[1], command)[-self.delay:] if self.delay else ()
        return telegraph.unwrap(observation), recent

    def action(self, state, remaining, abort=False):
        if abort:
            return self.fallback
        word = current_state(*state, self.transitions)
        return self.policy.get(word, KEEP)


class ConstantPerReset(Uniform):
    def start(self, _observation):
        return self.random.choice(self.commands)

    def advance(self, command, _chosen, _observation):
        return command

    def action(self, command, remaining, abort=False):
        return self.fallback if abort else command


def gather(design, family, law, seed, count, make):
    world = design.Episodes(family, law, 0, seed)
    try:
        capability = world.pressure_capability()
        commands = tuple(sorted(set(capability.allowed_commands) - {world.interface.fallback}))
        limit = (world.interface.horizon + 1) * count
        trials = evidence.Trials(world, capability, limit, world.baseline, lambda _: world.raw)
        actor = make(commands, world.interface.fallback)
        with patch.object(world, 'discovery_scope', True):
            raw = trials.gather(DeadlineController(actor), count, 'checked_delayed_feedback')
        width = design.ceiling(family, law) - world.baseline
        data = [(*evidence.words_and_commands(trial, include_terminal=True), (score - world.baseline) / width)
                for trial, score in raw]
        return data, commands, world.spent, not trials.clean
    finally:
        world.close()


def compare(identity, *, fit=RESET_FIT, calibration=RESET_CHECK, collection=Uniform):
    family, law, draw = identity
    design = PANELS[family]
    seed = f'disclosed-readout-delay:{family}:{draw}'
    trials, commands, charge, failed = gather(
        design, family, law, f'{seed}:learning', fit + calibration,
        lambda available, fallback: collection(available, fallback, f'{seed}:exploration'),
    )
    learning, checking = trials[:fit], trials[fit:]
    words = tuple(sorted({word for row, _, _ in learning for word in row[:-1]}))
    supported = len(trials) == fit + calibration and 1 < len(words) <= 32
    if supported:
        learned = {d: transition_map(transition_rows(learning, d), 8) for d in DELAYS}
        scores = {d: predict_score(transition_rows(checking, d), learned[d], len(words)) for d in DELAYS}
        latent = max(DELAYS, key=lambda delay: scores[delay][0])
    rows = []
    for arm in ARMS:
        delay = latent if supported and arm == ARMS[-1] else 0
        gain, prediction, accuracy, assess_failed = 0., 0., 0., False
        if supported:
            policy, transitions = make_policy(words, commands, learned[delay], learning, delay)
            tested, _, _, assess_failed = gather(
                design, family, law, f'{seed}:assessment', ASSESS,
                lambda _commands, fallback: Actor(fallback, delay, policy, transitions),
            )
            prediction, accuracy = scores[delay]
            gain = mean(value for _, _, value in tested) if len(tested) == ASSESS else 0.
        rows.append(dict(family=family, law=law, draw=draw, arm=arm, delay=delay, log_prediction=prediction,
                         accuracy=accuracy, gain=gain, categories=len(words), fit_charge=charge,
                         supported=supported, scope_failure=failed or assess_failed))
    return rows


if __name__ == '__main__':
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument('--first-draw', required=True, type=int)
    cli.add_argument('--draws', default=12, type=int)
    cli.add_argument('--output', required=True, type=Path)
    cli.add_argument('--families', nargs='+', choices=PANELS, default=tuple(PANELS))
    cli.add_argument('--fit-resets', type=int, default=RESET_FIT)
    cli.add_argument('--calibration-resets', type=int, default=RESET_CHECK)
    cli.add_argument('--constant-per-reset', action='store_true')
    args = cli.parse_args()
    if min(args.fit_resets, args.calibration_resets, args.draws) <= 0:
        cli.error('use a positive number of fitting, calibration and assessment draws')
    cases = product(args.families, REGIMES, range(args.first_draw, args.first_draw + args.draws))
    assess = partial(compare, fit=args.fit_resets, calibration=args.calibration_resets,
                     collection=ConstantPerReset if args.constant_per_reset else Uniform)
    with ProcessPoolExecutor(max_workers=4) as pool:
        write_csv(args.output, [row for group in pool.map(assess, cases) for row in group])
