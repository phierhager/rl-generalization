"""Infer a circular motion coordinate from labelled protected transitions."""

from collections import Counter, defaultdict
from dataclasses import astuple, dataclass
from itertools import combinations
from random import Random
from statistics import mean

import numpy as np

from wide_transfer import evidence_selected_control as discovery


CONTINUATION = 64
REPEATS, FINALISTS, CONFIRMATION = 4, 3, 8
AMPLITUDES = (.25, .50, .75, 1., 1.25, 1.50)


@dataclass(frozen=True)
class Calendar:
    cues: tuple
    period: int
    settled: int
    latch: int


@dataclass(frozen=True)
class Chart:
    cycle: tuple
    drives: tuple
    increments: tuple
    agreement: float
    locality: float


def within_blocks(histories, period):
    for observations, commands in histories:
        for time, command in enumerate(commands):
            if (time + 1) % period:
                yield observations[time], command, observations[time + 1]


def collapse(histories, period, commands):
    transitions = tuple(within_blocks(histories, period))
    cases = defaultdict(Counter)
    for before, command, after in transitions:
        if before != after:
            cases[command, after][before] += 1
    matches = set()
    for (command, after), origins in cases.items():
        if command not in commands or len(origins) < 5:
            continue
        count = sum(old != after and used == command for old, used, _ in transitions)
        if count and origins.total() / count >= .85:
            matches.add((command, after))
    return matches


def calendar(histories, commands, *, maximum_cues=2):
    if len(histories) < 12 or len({len(words) for words, _ in histories}) != 1:
        return None
    cue_folds = tuple({words[0] for words, _ in histories[fold::2]} for fold in (0, 1))
    if not 2 <= len(cue_folds[0]) <= maximum_cues or cue_folds[0] != cue_folds[1]:
        return None
    cues = tuple(sorted(cue_folds[0]))
    clocks = {tuple(time for time, word in enumerate(words) if word in cues) for words, _ in histories}
    if len(clocks) != 1:
        return None
    starts = next(iter(clocks))
    if len(starts) < 3 or starts != tuple(range(0, len(histories[0][0]), starts[1])):
        return None
    period = starts[1]
    choices = collapse(histories[::2], period, commands) & collapse(histories[1::2], period, commands)
    if len(choices) != 1:
        return None
    latch, settled = choices.pop()
    return Calendar(cues, period, settled, latch)


def motion_rows(histories, plan):
    special = {*plan.cues, plan.settled}
    return [(before, action, after) for before, action, after in within_blocks(histories, plan.period)
            if before not in special and after not in special and action != plan.latch]


def affinity(rows, words):
    index = {word: position for position, word in enumerate(words)}
    responses = defaultdict(Counter)
    for before, action, after in rows:
        if before != after and before in index and after in index:
            responses[before, action][index[after]] += 1
    graph = np.zeros((len(words), len(words)))
    for counts in responses.values():
        total = counts.total()
        if total < 4:
            continue
        for left, right in combinations(counts, 2):
            weight = counts[left] * counts[right] / total
            graph[left, right] += weight
            graph[right, left] += weight
    return graph


def ordering(graph):
    mass = graph.sum(axis=1)
    if min(mass) <= 0:
        return ()
    root = np.sqrt(mass)
    values, vectors = np.linalg.eigh(graph / np.outer(root, root))
    if values[-2] > .999999 or values[-3] - values[-4] < .015:
        return ()
    angles = np.arctan2(vectors[:, -2], vectors[:, -3])
    return tuple(np.argsort(angles, kind='stable').tolist())


def edges(cycle):
    return frozenset(frozenset(pair) for pair in zip(cycle, (*cycle[1:], cycle[0]), strict=True))


def increment(before, after, size):
    return (after - before + size / 2) % size / size - .5


def directed_steps(rows, cycle):
    rank = {word: position for position, word in enumerate(cycle)}
    samples = defaultdict(list)
    for before, action, after in rows:
        if before in rank and after in rank:
            samples[action].append(increment(rank[before], rank[after], len(cycle)))
    totals = {}
    for action, observed in samples.items():
        step = mean(observed)
        if (len(observed) >= 48 and .05 <= abs(step) <= .40
                and mean(abs(item - step) <= .095 for item in observed) >= .76):
            totals[action] = step
    return totals


def alphabet(rows):
    return {word for before, _, after in rows for word in (before, after)}


def checked_drives(folds, cycle):
    motion = [directed_steps(rows, cycle) for rows in folds]
    steps = {action: mean((estimate, motion[1][action])) for action, estimate in motion[0].items()
             if action in motion[1] and abs(estimate - motion[1][action]) < .05}
    if len(steps) != 2:
        return None
    drives = tuple(sorted(steps, key=steps.__getitem__))
    if not steps[drives[0]] < 0 < steps[drives[1]]:
        return None
    return drives, tuple(steps[action] for action in drives)


def fit(histories, plan):
    folds = [motion_rows(histories[fold::2], plan) for fold in (0, 1)]
    alphabets = tuple(map(alphabet, folds))
    if alphabets[0] != alphabets[1] or not 7 <= len(alphabets[0]) <= 96:
        return None
    words = sorted(alphabets[0])
    graphs = [affinity(rows, words) for rows in folds]
    parts = [ordering(graph) for graph in graphs]
    cycle = ordering(sum(graphs))
    if not cycle or not all(parts):
        return None
    match = min(len(edges(part) & edges(cycle)) / len(cycle) for part in parts)
    if match < .68:
        return None
    locality = min(sum(graph[left, right] for left, right in (tuple(pair) for pair in edges(cycle))) * 2
                   / graph.sum() for graph in graphs)
    if locality < .36:
        return None
    cycle = tuple(words[position] for position in cycle)
    effects = checked_drives(folds, cycle)
    return Chart(cycle, *effects, match, locality) if effects else None


TAG = 'compiled_circular_motion'


class Controller:
    guards, table = {}, {}

    def __init__(self, reference, specification, evidence):
        calendar, chart, self.sign, self.amplitude, self.mode = specification
        self.calendar, chart = Calendar(*calendar), Chart(*chart)
        self.reference, self.representation, self.fallback = reference, self, reference.fallback
        self.phase = {word: index for index, word in enumerate(chart.cycle)}
        self.drives, self.evidence = chart.drives, evidence
        self.steps = dict(zip(chart.drives, chart.increments, strict=True))
        self.offers = dict(enumerate((*chart.drives, self.calendar.latch)))

    def read(self, observation):
        return observation[0] if self.evidence else observation

    def advance_position(self, age, reading, previous, command):
        if age % self.calendar.period == 0:
            return (None, 0., None) if reading not in self.calendar.cues else (None, 0., self.calendar.cues.index(reading))
        last, lifted, cue = previous
        place = self.phase.get(reading)
        if place is None:
            return None, 0., None
        if last is None:
            return place, 0., cue
        change = increment(last, place, len(self.phase)) if self.mode != 'commands' else self.steps.get(command, 0.)
        lifted += change
        if self.mode == 'wrapped':
            lifted = (lifted + .5) % 1. - .5
        return place, lifted, cue

    def start(self, observation):
        word = self.read(observation)
        state = self.advance_position(0, word, (None, 0., None), None)
        return 0, self.reference.representation.start(word), state

    def advance(self, context, command, observation):
        time, baseline, previous = context
        word = self.read(observation)
        state = self.advance_position(time + 1, word, previous, command)
        return time + 1, self.reference.representation.advance(baseline, command, word), state

    def action(self, context, remaining, abort=False):
        if abort:
            return self.fallback
        _, baseline, (last, lifted, cue) = context
        if last is None or cue is None:
            return self.reference.action(baseline, remaining)
        target = self.amplitude * self.sign * (2 * cue - 1)
        error = (target - lifted + .5) % 1. - .5 if self.mode == 'wrapped' else target - lifted
        return self.calendar.latch if abs(error) <= .115 else self.drives[error > 0.]


def rules(calendar, chart, sign, amplitude, mode):
    return (((TAG, mode, (astuple(calendar), astuple(chart), sign, amplitude, mode)), ()),)


def restore(reference, _horizon, rules, *, evidence=False):
    actor = Controller(reference, rules[0][0][2], evidence)
    return discovery.base.DeadlineController(actor)


def screening_bank(calendar, chart, mode):
    return [rules(calendar, chart, sign, amplitude, mode) for amplitude in AMPLITUDES for sign in (-1, 1)]


def choose(trials, reference, bank, seed):
    if trials.available() < len(bank) * REPEATS + FINALISTS * CONFIRMATION:
        return ()
    actors = [restore(reference, trials.span - 1, offer, evidence=True) for offer in bank]
    random = Random(f'{seed}:payoff-order')

    def score(indices, repeats):
        samples = {index: [] for index in indices}
        orders = list(indices) * repeats
        random.shuffle(orders)
        for index in orders:
            result = trials.sample(actors[index], 'decision_payoff')
            if result is None:
                return None
            samples[index].append(result[1])
        return samples

    screen = score(range(len(actors)), REPEATS)
    if not screen:
        return ()
    finalists = sorted(screen, key=lambda index: (-mean(screen[index]), index))[:FINALISTS]
    checked = score(finalists, CONFIRMATION)
    if not checked:
        return ()
    best = max(checked, key=lambda index: (mean(checked[index]), -index))
    return bank[best] if mean(checked[best]) > trials.floor + .02 else ()
