"""Share terminal-return evidence across histories with repeated observations."""

from collections import Counter, defaultdict
from dataclasses import dataclass
from random import Random

import numpy as np

from wide_transfer import acquired_readout_roles as readout
from wide_transfer.envelope_learner import DeadlineController
from wide_transfer.history_repair_study import tuples
from wide_transfer.readout_history_contrasts import MEMORY, PENALTY


TAG = 'contextual_readouts'
MODES = ('pooled', 'aligned')
MIN_ALIGNMENT = 6


@dataclass(frozen=True)
class Reading:
    token: int
    context: int | None


@dataclass(frozen=True)
class Commitment:
    cue: int
    command: int
    readings: tuple[tuple[Reading, ...], ...]


def features(cue, histories, alignment):
    recorded = Counter({(cue,): 1.})
    for role, history in enumerate(histories):
        if not history:
            continue
        scale = 1. / len(history)
        for reading in history:
            token = alignment.get((role, reading.context, reading.token), reading.token)
            recorded[cue, role, token] += scale
    return recorded


@dataclass(frozen=True)
class Contrast:
    mode: str
    alignment: dict
    coefficients: dict
    decisions: dict

    def choose(self, cue, histories):
        observations = features(cue, histories, self.alignment)
        scored = [(sum(amount * self.coefficients.get((action, key), 0.)
                       for key, amount in observations.items()), action)
                  for action in self.decisions.get(cue, ())]
        value, action = max(scored, default=(0., None))
        return action if value > .002 else None


class ContextualReadouts(readout.ReadoutPolicy):
    def __init__(self, reference, roles, passive, markers, choose, cues, *, evidence):
        super().__init__(reference, roles, passive, None, cues, timing=True, evidence=evidence)
        self.marker_cues = frozenset(markers).difference(self.producers)
        self.owner = {role.cue: index for index, role in enumerate(roles)}
        self.decide = choose

    def start(self, observation):
        return super().start(observation), ((),)*len(self.roles), (None,)*len(self.roles), None

    def advance(self, state, action, observation):
        previous, readings, markers, active = state
        current = super().advance(previous, action, observation)
        _, cue, _, ages = current
        last = previous[1]
        if last in self.owner and action == self.producers[last]:
            active = self.owner[last]
        if active is not None and cue in self.marker_cues:
            markers = (*markers[:active], cue, *markers[active+1:])
        candidates = [index for index, (age, role) in enumerate(zip(ages, self.roles, strict=True))
                      if age in role.delays and cue in role.tokens and cue not in self.passive]
        if len(candidates) == 1:
            index, = candidates
            recorded = (*readings[index][-(MEMORY-1):], Reading(cue, markers[index]))
            readings = (*readings[:index], recorded, *readings[index+1:])
        return current, readings, markers, active

    def action(self, state, remaining, abort=False):
        if abort:
            return self.fallback
        (reference, cue, _, _), readings, _, _ = state
        if cue in self.producers:
            return self.producers[cue]
        if cue in self.cues and any(readings):
            command = self.decide(cue, readings)
            if command is not None:
                if self.evidence:
                    self.visits.append(Commitment(cue, command, readings))
                return command
        return self.reference.action(reference, remaining)


def candidate_markers(episodes, passive):
    counts = Counter(token for path in episodes for token in path)
    total = counts.total()
    return tuple(sorted(token for token, count in counts.items() if token in passive and 5 * count < total))


def randomized_records(sample, reference, roles, passive, markers, cues, commands, seed):
    assignments = Random(f'readout-history-assignments:{seed}')
    records = []
    for _ in range(readout.FIT_RESETS):
        actor = ContextualReadouts(reference, roles, passive, markers, lambda *_: assignments.choice(commands),
                                   cues, evidence=True)
        _, raw, safe = sample(actor)
        if not safe:
            return records, 1
        records.append((raw, tuple(actor.visits)))
    return records, 0


def majority(readings):
    if not readings:
        return None
    token, count = Counter(readings).most_common(1)[0]
    return token if 2 * count > len(readings) else None


def align(samples, roles):
    """Propose a binary recoding when a public marker reverses repeated readings."""
    votes = defaultdict(lambda: [[], []])
    for trial, (_, visits) in enumerate(samples):
        if not visits:
            continue
        for index, (role, history) in enumerate(zip(roles, visits[-1].readings, strict=True)):
            if len(role.tokens) != 2:
                continue
            unmarked = majority([entry.token for entry in history if entry.context is None])
            if unmarked is None:
                continue
            marked = defaultdict(list)
            for entry in history:
                if entry.context is not None:
                    marked[entry.context].append(entry.token)
            for marker, values in marked.items():
                consensus = majority(values)
                if consensus is not None:
                    votes[index, marker][trial % 2].append(consensus != unmarked)
    corrections = {}
    for (index, marker), splits in votes.items():
        if all(len(split) >= MIN_ALIGNMENT and 4 * sum(split) > 3 * len(split) for split in splits):
            first, second = roles[index].tokens
            corrections.update({(index, marker, first): second, (index, marker, second): first})
    return corrections


def fit(samples, roles, *, mode):
    """Pool the same randomized commitments, optionally aligning public readings first."""
    if mode not in MODES:
        raise ValueError('provide a registered pooled-reading comparison')
    alignment = align(samples, roles) if mode == 'aligned' else {}
    records, returns, commands = [], [], defaultdict(set)
    for value, visits in samples:
        record = Counter()
        for visit in visits:
            commands[visit.cue].add(visit.command)
            for key, amount in features(visit.cue, visit.readings, alignment).items():
                record[visit.command, key] += amount
        records.append(record)
        returns.append(value)
    keys = tuple(sorted(set().union(*records)))
    if not keys:
        return Contrast(mode, alignment, {}, {})
    design = np.array([[row[key] for key in keys] for row in records], dtype=float)
    outcomes = np.asarray(returns, dtype=float)
    design -= design.mean(axis=0)
    outcomes -= outcomes.mean()
    trials, columns = design.shape
    if columns <= trials:
        weights = np.linalg.solve(design.T @ design + PENALTY * np.eye(columns), design.T @ outcomes)
    else:
        weights = design.T @ np.linalg.solve(design @ design.T + PENALTY * np.eye(trials), outcomes)
    decisions = {cue: tuple(sorted(actions)) for cue, actions in commands.items() if len(actions) >= 2}
    return Contrast(mode, alignment, dict(zip(keys, map(float, weights), strict=True)), decisions)


def encode(contrast, roles, passive, markers):
    codes = tuple((role.cue, role.command, role.delays, role.tokens) for role in roles)
    header = (TAG, contrast.mode, codes, tuple(sorted(passive)), tuple(markers),
              tuple(sorted(contrast.alignment.items())), tuple(sorted(contrast.coefficients.items())))
    return ((header, ()), *sorted(contrast.decisions.items()))


def restore(reference, rules, *, evidence=False):
    ((tag, mode, codes, passive, markers, alignment, coefficients), empty), *decisions = tuples(rules)
    if tag != TAG or empty or mode not in MODES or not codes:
        raise ValueError('pooled readout policies require scoped producers and a registered summary')
    roles = tuple(readout.Role(*code) for code in codes)
    contrast = Contrast(mode, dict(alignment), dict(coefficients), dict(decisions))
    return DeadlineController(ContextualReadouts(reference, roles, frozenset(passive), markers, contrast.choose,
                                                contrast.decisions, evidence=evidence))
