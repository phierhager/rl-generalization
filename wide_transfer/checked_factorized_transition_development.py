"""Pool rare context and actuator transitions only when independent evidence supports it."""

import argparse
from collections import Counter, defaultdict
from concurrent.futures import ProcessPoolExecutor
from itertools import permutations, product
from math import log
from pathlib import Path
from statistics import mean
from types import SimpleNamespace
from unittest.mock import patch

import numpy as np

from confirmatory.study import write_csv
from wide_transfer import clock_return_lookahead_development as lookahead
from wide_transfer import contextual_delay_model_development as contextual
from wide_transfer.context_exogeneity_development import group_labels
from wide_transfer.panel import REGIMES
from wide_transfer.scope_monitor_tasks import KEEP, SECURE


clock, feedback, disclosed = lookahead.clock, lookahead.feedback, lookahead.design
FIT, CHECK, VERIFY, HOLDOUT = 20, 8, 8, 8
VARIANTS = 'disclosed', 'random_context_renewal', 'action_driven_context_renewal'


class RenewalLatch(disclosed.tasks.LatchExchange):
    def initialize(self):
        super().initialize()
        self.targets = list(self.targets)
        self.renewals = tuple(self.rng.random() for _ in range(self.horizon))

    def update(self, command, regime, active):
        super().update(command, regime, active)
        self.targets[self.age + 1] = self.targets[self.age] ^ self.renews(command, self.renewals[self.age])


class RandomRenewal(RenewalLatch):
    @staticmethod
    def renews(_command, value):
        return value < .02


class ActionRenewal(RenewalLatch):
    @staticmethod
    def renews(command, value):
        return command == SECURE and value < .06


def make_design(variant):
    if variant == VARIANTS[0]:
        return disclosed
    task = RandomRenewal if variant == VARIANTS[1] else ActionRenewal

    class Episodes(disclosed.Episodes):
        def __init__(self, family, law, switch, seed):
            with patch.dict(disclosed.TASKS, {disclosed.tasks.LATCH: task}):
                super().__init__(family, law, switch, seed)

    return SimpleNamespace(**dict(vars(disclosed), Episodes=Episodes))


def align(modal, commands):
    groups = defaultdict(list)
    labels = group_labels(modal, commands)
    for word, identity in sorted(labels.items()):
        groups[identity].append(word)
    first = groups[0]
    if not 1 < len(groups) or not 2 <= len(first) <= 6:
        return None
    order = {0: tuple(first)}
    for group, words in groups.items():
        if group == 0:
            continue
        if len(words) != len(first):
            return None
        possible = []
        for matched in permutations(words):
            mapped = dict(zip(first, matched, strict=True))
            if all(mapped.get(modal.get((word, action))) == modal.get((mapped[word], action))
                   for word, action in product(first, commands)):
                possible.append(matched)
        if len(possible) != 1:
            return None
        order[group] = possible[0]
    return labels, order


def samples(records, delays, modal, allowed):
    for words, commands, _ in records:
        reconstructed = []
        for age, reading in enumerate(words):
            lag = delays.get(reading, 0)
            reconstructed.append(feedback.current_state(reading, commands[max(0, age - lag):age], modal))
        yield [(reconstructed[age], commands[age], reconstructed[age + 1])
               for age in range(max(feedback.DELAYS), len(commands) - 1) if commands[age] in allowed]


def pooled_fit(training, assignment, spec, word_index):
    labels, groups = assignment
    within = {word: index for words in groups.values() for index, word in enumerate(words)}
    drift, noise, events = defaultdict(Counter), defaultdict(Counter), defaultdict(Counter)
    for history in training:
        for origin, command, target in history:
            initial = labels[origin]
            arrived = labels[target]
            drift[initial][arrived] += 1
            if arrived != initial:
                events[initial][command] += 1
            else:
                modal = spec.dynamics[origin, command]
                noise[within[modal]][within[target]] += 1
    kernel = np.empty((len(word_index), len(spec.commands), len(word_index)))
    for word, command in product(spec.words, spec.commands):
        group = labels[word]
        successor = within[spec.dynamics[word, command]]
        for target in spec.words:
            jitter, jumps = noise[successor], drift[group]
            switch = (jumps[labels[target]] + .25 / len(groups)) / (jumps.total() + .25)
            response = (jitter[within[target]] + .25 / len(groups[group])) / (jitter.total() + .25)
            kernel[word_index[word], spec.commands.index(command), word_index[target]] = switch * response
    return kernel, events, sum(day.total() for day in events.values())


def compare_models(validation, empirical, pooled, events, assignment, commands, words):
    labels, _ = assignment
    command_index = {command: index for index, command in enumerate(commands)}
    local_contrasts = []
    evidence = peak = 0.
    for history in validation:
        for first, action, last in history:
            source, assignment_index, outcome = words[first], command_index[action], words[last]
            local_contrasts.append(log(pooled[source, assignment_index, outcome]) -
                                   log(empirical[source, assignment_index, outcome]))
            if labels[first] != labels[last]:
                ballot = events[labels[first]]
                evidence += log((ballot[action] + 1.) * len(commands) / (ballot.total() + len(commands)))
                peak = max(peak, evidence)
    return mean(local_contrasts), peak


def checked_kernels(training, validation, delays, spec, words):
    commands, modal = spec.commands, spec.dynamics
    allowed = set(commands)
    learning = list(samples(training, delays, modal, allowed))
    checking = list(samples(validation, delays, modal, allowed))
    vocabulary = set(words)
    empirical = np.full((len(words), len(commands), len(words)), .25 / len(words))
    for history in learning:
        for first, action, last in history:
            if first in words and last in words:
                empirical[words[first], commands.index(action), words[last]] += 1
    empirical /= empirical.sum(axis=2, keepdims=True)

    alignment = align(modal, commands)
    gain, action_evidence, changes, pooled = None, None, 0, None
    complete = all((word, action) in modal for word, action in product(words, commands))
    covered = all(first in vocabulary and last in vocabulary for batches in (learning, checking)
                  for history in batches for first, _, last in history)
    checked = any(checking) and covered
    if complete and checked and alignment is not None:
        pooled, events, changes = pooled_fit(learning, alignment, spec, words)
        gain, action_evidence = compare_models(checking, empirical, pooled, events, alignment, commands, words)
    accepted = pooled is not None and gain >= .002 and action_evidence < log(40)
    metrics = dict(aligned=alignment is not None, accepted=accepted, log_score_lift=gain,
                   action_dependence_evidence=action_evidence, training_context_changes=changes)
    return empirical, pooled if accepted else None, metrics


class Operator(lookahead.Lookahead):
    def __init__(self, fallback, delays, spec, words, table):
        super().__init__(fallback, max(delays.values()), spec, words, table)
        self.delays = delays

    def action(self, history, remaining, abort=False):
        (reading, commands), age = history
        if abort or age >= len(self.plan):
            return self.fallback
        delay = self.delays.get(reading, 0)
        state = feedback.current_state(reading, commands[-delay:] if delay else (), self.transitions)
        return self.spec.commands[self.plan[age, self.words[state]]] if state in self.words else KEEP


def compare(identity):
    variant, family, law, draw = identity
    design = make_design(variant)
    seed = f'disclosed-factorized-planning:{family}:{draw}'
    episodes, commands, charge, scope = feedback.gather(
        design, family, law, f'{seed}:fitting', FIT + CHECK + VERIFY + HOLDOUT,
        lambda available, fallback: feedback.Uniform(available, fallback, f'{seed}:commands'))
    if len(episodes) != FIT + CHECK + VERIFY + HOLDOUT:
        raise ValueError('each method needs the same independently partitioned histories')
    learning = episodes[:FIT]
    selection = episodes[FIT:FIT + CHECK]
    delay_check = episodes[FIT + CHECK:FIT + CHECK + VERIFY]
    validation = episodes[FIT + CHECK + VERIFY:]
    _, global_model, local_model = contextual.select(learning, selection, delay_check)
    delays, counts, _, _ = local_model if local_model[-1] else global_model
    modal = {key: feedback.modal(value) for key, value in counts.items()}
    spec = clock.reward.ReturnDesign(commands, modal)
    horizon = max(len(pressed) for _, pressed, _ in learning)
    basis = clock.temporal_features(horizon)['clock_harmonics']
    words, _, credits = lookahead.forecast(spec, counts, basis @ clock.fit(learning, spec, delays, basis))
    empirical, pooled, metrics = checked_kernels(learning, validation, delays, spec, words)
    ordinary = dict(lookahead.planning_tables(empirical, credits))
    selected = dict(lookahead.planning_tables(pooled, credits))[horizon] if pooled is not None else ordinary[4]
    for arm, table in (('four_steps', ordinary[4]), ('full_empirical', ordinary[horizon]), ('checked_factorization', selected)):
        def assess(_commands, fallback):
            return Operator(fallback, delays, spec, words, table)

        tested, _, _, failed = feedback.gather(design, family, law, f'{seed}:assessment', feedback.ASSESS, assess)
        if len(tested) != feedback.ASSESS:
            raise ValueError('each candidate requires a complete independent assessment')
        yield dict(variant=variant, family=family, law=law, draw=draw, arm=arm,
                   charge=charge, different_delays=local_model[-1], **metrics,
                   gain=mean(value for _, _, value in tested),
                   scope_failure=scope or failed)


def evaluate(identity):
    return list(compare(identity))


if __name__ == '__main__':
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument('--first-draw', type=int, required=True)
    cli.add_argument('--draws', type=int, default=12)
    cli.add_argument('--output', required=True, type=Path)
    args = cli.parse_args()
    roster = product(((VARIANTS[0], clock.FAMILIES[0]), *((variant, clock.FAMILIES[1]) for variant in VARIANTS)),
                     REGIMES, range(args.first_draw, args.first_draw + args.draws))
    with ProcessPoolExecutor(max_workers=4) as pool:
        write_csv(args.output, [row for group in pool.map(evaluate, ((v, f, law, draw) for (v, f), law, draw in roster))
                                for row in group])
