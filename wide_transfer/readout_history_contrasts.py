"""Fit matched terminal-return contrasts for different summaries of acquired readings."""

from collections import Counter, defaultdict
from dataclasses import dataclass
from itertools import combinations
from random import Random

import numpy as np

from wide_transfer import acquired_readout_roles as readout
from wide_transfer.envelope_learner import DeadlineController
from wide_transfer.history_repair_study import tuples


MODES = ('latest', 'counts', 'ordered')
MEMORY = 8
PENALTY = .5
TAG = 'readout_history'


@dataclass(frozen=True)
class Commitment:
    cue: int
    command: int
    readings: tuple[tuple[int, ...], ...]


def summaries(readings, mode):
    if mode == 'latest':
        return tuple(history[-1:] for history in readings)
    if mode == 'counts':
        return tuple(tuple(sorted(history[-MEMORY:])) for history in readings)
    if mode == 'ordered':
        return tuple(history[-MEMORY:] for history in readings)
    raise ValueError('provide a registered acquired-reading summary')


def features(cue, readings, mode):
    available = tuple((index, value) for index, value in enumerate(summaries(readings, mode)) if value)
    return ((cue, ()), *((cue, (item,)) for item in available), *((cue, pair) for pair in combinations(available, 2)))


@dataclass(frozen=True)
class Contrast:
    mode: str
    coefficients: dict
    decisions: dict

    def choose(self, cue, readings):
        keys = features(cue, readings, self.mode)
        scores = [(sum(self.coefficients.get((command, key), 0.) for key in keys), command)
                  for command in self.decisions.get(cue, ())]
        value, command = max(scores, default=(0., None))
        return command if value > .002 else None


def fit(trials, commands, mode):
    """Fit using the actual randomized commitments and one return per reset."""
    observed = defaultdict(set)
    values, rows = [], []
    for raw, visits in trials:
        values.append(raw)
        counter = Counter()
        for visit in visits:
            if visit.command not in commands:
                raise ValueError('an assigned command must belong to the randomized commitment menu')
            observed[visit.cue].add(visit.command)
            counter.update((visit.command, key) for key in features(visit.cue, visit.readings, mode))
        rows.append(counter)
    keys = tuple(sorted(set().union(*rows)))
    if not keys:
        return Contrast(mode, {}, {})
    design = np.array([[row[key] for key in keys] for row in rows], dtype=float)
    design -= design.mean(axis=0)
    returns = np.asarray(values, dtype=float)
    returns -= returns.mean()
    examples, width = design.shape
    if width <= examples:
        coefficients = np.linalg.solve(design.T@design + PENALTY*np.eye(width), design.T@returns)
    else:
        coefficients = design.T@np.linalg.solve(design@design.T + PENALTY*np.eye(examples), returns)
    fitted = {key: float(value) for key, value in zip(keys, coefficients, strict=True)}
    decisions = {cue: tuple(sorted(actions)) for cue, actions in observed.items() if len(actions) > 1}
    return Contrast(mode, fitted, decisions)


class HistoryReadouts(readout.ReadoutPolicy):
    def __init__(self, reference, roles, passive, choose, cues, *, evidence):
        super().__init__(reference, roles, passive, None, cues, timing=True, evidence=evidence)
        self.decide = choose

    def start(self, observation):
        return super().start(observation), ((),)*len(self.roles)

    def advance(self, state, action, observation):
        previous, histories = state
        current = super().advance(previous, action, observation)
        _, code, _, ages = current
        candidates = [index for index, (age, role) in enumerate(zip(ages, self.roles, strict=True))
                      if age in role.delays and code in role.tokens and code not in self.passive]
        if len(candidates) == 1:
            index, = candidates
            history = (*histories[index][-(MEMORY-1):], code)
            histories = (*histories[:index], history, *histories[index+1:])
        return current, histories

    def action(self, state, remaining, abort=False):
        if abort:
            return self.fallback
        (reference, cue, _, _), histories = state
        if cue in self.producers:
            return self.producers[cue]
        if cue in self.cues and any(histories):
            choice = self.decide(cue, histories)
            if choice is not None:
                if self.evidence:
                    self.visits.append(Commitment(cue, choice, histories))
                return choice
        return self.reference.action(reference, remaining)


def randomized_records(sample, reference, roles, passive, cues, commands, seed):
    assignments = Random(f'readout-history-assignments:{seed}')
    records = []
    for _ in range(readout.FIT_RESETS):
        actor = HistoryReadouts(reference, roles, passive, lambda *_: assignments.choice(commands), cues, evidence=True)
        _, raw, safe = sample(actor)
        if not safe:
            return records, 1
        records.append((raw, tuple(actor.visits)))
    return records, 0


def encode(contrast, roles, passive):
    coefficients = tuple(sorted(contrast.coefficients.items()))
    codes = tuple((role.cue, role.command, role.delays, role.tokens) for role in roles)
    header = TAG, contrast.mode, codes, tuple(sorted(passive)), coefficients
    return ((header, ()), *sorted(contrast.decisions.items()))


def restore(reference, rules, *, evidence=False):
    ((tag, mode, codes, passive, coefficients), empty), *decisions = tuples(rules)
    if tag != TAG or empty or mode not in MODES or not codes:
        raise ValueError('ordered readout policies require scoped producers and supported commands')
    roles = tuple(readout.Role(*code) for code in codes)
    contrast = Contrast(mode, dict(coefficients), dict(decisions))
    return DeadlineController(HistoryReadouts(reference, roles, frozenset(passive), contrast.choose,
                                              contrast.decisions, evidence=evidence))
