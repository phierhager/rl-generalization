"""Estimate the contributions of protected action fragments from terminal returns."""

from random import Random

import numpy as np

from wide_transfer import cyclic_motion as periods
from wide_transfer import evidence_selected_control as discovery


TAG = 'compiled_aggregate_pulse_credit'
REFERENCE = (None, 0)
MAX_PULSE, MAX_CUES = 8, 6
RIDGE, SMOOTHING = .015, .08


def calendar(histories, commands, *, expected_period=None):
    if len(histories) < 12 or len({len(words) for words, _ in histories}) != 1:
        return None
    horizon = len(histories[0][0])
    lengths = (expected_period,) if expected_period else range(3, horizon // 3 + 1)
    proposals = []
    for period in lengths:
        if horizon % period or horizon < 3 * period:
            continue
        groups = [{word for words, _ in histories[fold::2] for word in words[::period]} for fold in (0, 1)]
        if groups[0] != groups[1] or not 2 <= len(groups[0]) <= MAX_CUES:
            continue
        if any(word in groups[0] and age % period for words, _ in histories for age, word in enumerate(words)):
            continue
        options = periods.collapse(histories[::2], period, commands) & periods.collapse(histories[1::2], period, commands)
        if len(options) == 1:
            latch, settled = options.pop()
            proposals.append(periods.Calendar(tuple(sorted(groups[0])), period, settled, latch))
    return proposals[0] if len(proposals) == 1 else None


def programs(calendar, allowed, idle):
    drives = [action for action in allowed if action not in (idle, calendar.latch)]
    return (REFERENCE, *((action, length) for action in drives
                         for length in range(1, min(MAX_PULSE, calendar.period - 2) + 1)))


class Controller:
    guards, table = {}, {}

    def __init__(self, reference, calendar, mappings, evidence, *, assignment=None, seed=None):
        self.reference, self.representation, self.fallback = reference, self, reference.fallback
        self.calendar, self.mappings, self.evidence = calendar, dict(mappings), evidence
        self.assignment = assignment
        self.random = Random(seed) if assignment else None
        drives = tuple(sorted({command for command, _ in self.mappings.values() if command is not None}))
        self.offers = dict(enumerate((*drives, calendar.latch)))

    def read(self, observation):
        return observation[0] if self.evidence else observation

    def block(self, reading):
        if reading not in self.calendar.cues:
            return REFERENCE
        return self.random.choice(self.assignment) if self.assignment else self.mappings.get(reading, REFERENCE)

    def start(self, observation):
        word = self.read(observation)
        return 0, self.reference.representation.start(word), self.block(word)

    def advance(self, context, action, observation):
        time, baseline, selected = context
        word = self.read(observation)
        if (time + 1) % self.calendar.period == 0:
            selected = self.block(word)
        return time + 1, self.reference.representation.advance(baseline, action, word), selected

    def action(self, context, remaining, abort=False):
        if abort:
            return self.fallback
        time, baseline, (command, length) = context
        tick = time % self.calendar.period
        if command is not None and 1 <= tick <= length + 1:
            return command if tick <= length else self.calendar.latch
        return self.reference.action(baseline, remaining)


def restore(reference, _horizon, rules, *, evidence=False):
    plan, mappings = rules[0][0][2]
    return discovery.base.DeadlineController(Controller(reference, periods.Calendar(*plan), mappings, evidence))


def recorded(calendar, options, trial):
    words, commands = discovery.words_and_commands(trial)
    cases = []
    for start in range(0, len(words), calendar.period):
        if start + calendar.period > len(words) or words[start] not in calendar.cues:
            return ()
        chunk = commands[start + 1:start + calendar.period]
        if calendar.latch not in chunk:
            fragment = REFERENCE
        else:
            stop = chunk.index(calendar.latch)
            if stop == 0 or len(set(chunk[:stop])) != 1:
                return ()
            fragment = chunk[0], stop
        if fragment not in options:
            return ()
        cases.append((words[start], fragment))
    return tuple(cases)


def design_matrix(records, labels, programs, contextual):
    index = {(cue, fragment): column for column, (cue, fragment) in enumerate(
        (cue, fragment) for cue in (labels if contextual else (None,)) for fragment in programs[1:])}
    matrix = np.zeros((len(records), len(index)))
    for row, example in enumerate(records):
        for cue, fragment in example:
            if fragment != REFERENCE:
                matrix[row, index[cue if contextual else None, fragment]] += 1. / len(example)
    return matrix, index


def penalty(index):
    rows = []
    for (cue, (action, count)), column in index.items():
        neighbors = tuple(index.get((cue, (action, step))) for step in (count - 1, count + 1))
        if None in neighbors:
            continue
        row = np.zeros(len(index))
        row[column] = -2.
        row[list(neighbors)] = 1.
        rows.append(row)
    ridge = RIDGE * np.eye(len(index))
    if not rows:
        return ridge
    difference = np.stack(rows)
    return ridge + SMOOTHING * difference.T @ difference


def fit(records, payoffs, calendar, options, *, contextual, training):
    matrix, index = design_matrix(records, calendar.cues, options, contextual)
    regularizer = penalty(index)
    target = np.asarray(payoffs)
    estimates = []
    for fold in (0, 1):
        predictors, observed = matrix[fold:training:2], target[fold:training:2]
        estimates.append(np.linalg.solve(predictors.T @ predictors + regularizer, predictors.T @ observed))
    weights = np.min(estimates, axis=0)
    predicted = matrix[training:] @ np.mean(estimates, axis=0)
    error = float(np.mean((predicted - target[training:]) ** 2))
    bindings = []
    for cue in calendar.cues:
        def value(fragment):
            return 0. if fragment == REFERENCE else weights[index[cue if contextual else None, fragment]]
        bindings.append((cue, max(options, key=value)))
    model = (calendar.cues, calendar.period, calendar.settled, calendar.latch), tuple(bindings)
    return (((TAG, 'aggregate', model), ()),), error
