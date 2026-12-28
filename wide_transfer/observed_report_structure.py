"""Find repeatable report groups and compose policy candidates from public histories."""

from collections import Counter
from dataclasses import dataclass
from itertools import combinations, permutations, product
from math import log, prod
from random import Random

import numpy as np

from wide_transfer.history_return_contrast_development import unwrap


MAX_GROUPS, MAX_REPORTS, SEARCH_NODES = 4, 16, 4_096


@dataclass(frozen=True)
class ReportStructure:
    period: int
    idle_word: int
    queries: tuple
    report_groups: tuple
    dominance: int

    def record(self):
        return self.period, self.idle_word, self.queries, self.report_groups, self.dominance


def phase_score(first, second, period, idle):
    hits, totals = [0] * period, [0] * period
    for episode in first:
        for step, word in enumerate(episode):
            phase = step % period
            hits[phase] += word != idle
            totals[phase] += 1
    likelihoods = [(log((hit + .5) / (total + 1)), log((total - hit + .5) / (total + 1)))
                   for hit, total in zip(hits, totals, strict=True)]
    return sum(likelihoods[step % period][word == idle] for episode in second for step, word in enumerate(episode))


def clock_period(trajectories, idle):
    first, second = trajectories[::2], trajectories[1::2]
    length = sum(map(len, trajectories))
    scores = [(phase_score(first, second, period, idle) + phase_score(second, first, period, idle)
               - .5 * period * log(length), -period)
              for period in range(1, max(2, min(map(len, trajectories))//3 + 1))]
    return -max(scores)[1]


def unique_partition(symbols, cooccurrences, groups):
    neighbors = {word: {other for other in symbols if frozenset((word, other)) in cooccurrences} for word in symbols}
    order = sorted(symbols, key=lambda word: (-len(neighbors[word]), word))
    solutions = []
    explored = 0

    def visit(index, classes):
        nonlocal explored
        explored += 1
        if len(solutions) > 1 or explored > SEARCH_NODES:
            return
        if index == len(order):
            if len(classes) == groups:
                solutions.append(tuple(sorted(tuple(sorted(block)) for block in classes)))
            return
        word = order[index]
        for group, values in enumerate(classes):
            if not (neighbors[word] & values):
                visit(index + 1, (*classes[:group], values | {word}, *classes[group+1:]))
        if len(classes) < groups:
            visit(index + 1, (*classes, {word}))

    visit(0, ())
    return solutions[0] if len(solutions) == 1 and explored <= SEARCH_NODES else ()


def infer(histories):
    """Return a report partition only when a separate cohort supports its grouping."""
    trajectories = [tuple(words[:len(pressed)]) for words, pressed, _ in histories]
    if len(trajectories) < 4 or not all(trajectories):
        return None
    idle, _ = Counter(word for episode in trajectories for word in episode).most_common(1)[0]
    period = clock_period(trajectories, idle)
    if period == 1:
        return None
    windows = [[episode[start:start+period] for episode in trajectories[fold::2]
                for start in range(0, len(episode)-period+1, period)] for fold in (0, 1)]
    observed = [Counter(word for word in window if word != idle) for split in windows for window in split]
    queries = tuple(sorted(word for word in observed[0] if all(window[word] == 1 for window in observed)))
    if not 1 <= len(queries) <= MAX_GROUPS:
        return None
    query_set = set(queries)
    report_windows = []
    for split in windows:
        reports = []
        for window in split:
            end = next(age for age, word in enumerate(window) if word in query_set)
            reports.append(Counter(word for word in window[:end] if word != idle))
        report_windows.append(reports)
    first, second = report_windows
    symbols = set.union(*(set(report) for report in first))
    if not len(queries) <= len(symbols) <= MAX_REPORTS or any(set(window) - symbols for window in second):
        return None
    maximum = max(max(count.values(), default=0) for count in first)
    for minimum in range(1, maximum + 1):
        dominant = [{word for word, count in report.items() if count >= minimum} for report in first]
        cooccurrences = {frozenset(pair) for readings in dominant for pair in combinations(readings, 2)}
        groups = unique_partition(symbols, cooccurrences, len(queries))
        if groups and all(sum(counts[word] >= minimum for word in group) == 1
                          for counts in second for group in groups):
            return ReportStructure(period, idle, queries, groups, minimum)
    return None


class GroupedPolicy:
    """Use a verified report group at each query and retain the reference elsewhere."""

    def __init__(self, structure, assignments, commands, reference):
        self.structure, self.assignments, self.commands = structure, assignments, commands
        self.reference, self.fallback = reference, reference.fallback
        self.representation = self
        self.guards, self.table = {}, {}
        self.vocabulary = {word: index for index, word in enumerate(word for group in structure.report_groups for word in group)}
        self.queries = {word: index for index, word in enumerate(structure.queries)}
        self.group_codes = tuple(tuple(self.vocabulary[word] for word in group) for group in structure.report_groups)

    def counted(self, counts, word):
        if word not in self.vocabulary:
            return counts
        index = self.vocabulary[word]
        return counts[:index] + (counts[index] + 1,) + counts[index + 1:]

    def start(self, observation):
        word = unwrap(observation)
        counts = self.counted((0,) * len(self.vocabulary), word)
        return 0, word, counts, self.reference.representation.start(observation)

    def advance(self, state, command, observation):
        age, _, counts, reference = state
        age += 1
        if age % self.structure.period == 0:
            counts = (0,) * len(counts)
        word = unwrap(observation)
        ref_state = self.reference.representation.advance(reference, command, observation)
        return age, word, self.counted(counts, word), ref_state

    def action(self, state, remaining, abort=False):
        _, word, counts, reference = state
        if abort or word not in self.queries:
            return self.reference.action(reference, remaining, abort)
        group = self.assignments[self.queries[word]]
        evidence = tuple(counts[index] for index in self.group_codes[group])
        maximum = max(evidence)
        if maximum < self.structure.dominance or evidence.count(maximum) > 1:
            return self.reference.action(reference, remaining)
        return self.commands[group][evidence.index(maximum)]

    def contradiction(self, _state, _command, _outcome):
        return False

    def record(self):
        return dict(structure=self.structure.record(), roles=self.assignments, labels=self.commands)


def programs(structure, commands, seed, cap):
    roles = tuple(permutations(range(len(structure.report_groups))))
    options = tuple(tuple(permutations(commands, len(group))) for group in structure.report_groups)
    size = len(roles) * prod(map(len, options))
    if size <= cap:
        return tuple(product(roles, product(*options)))
    random = Random(seed)
    sampled = {}
    while len(sampled) < cap:
        proposal = random.choice(roles), tuple(random.choice(choices) for choices in options)
        sampled[proposal] = None
    return tuple(sampled)


def decisions(histories, structure):
    records = []
    for words, commands, payout in histories:
        blocks = []
        for start in range(0, len(commands)-structure.period+1, structure.period):
            counts, context = Counter(), []
            end = start + structure.period
            for word, command in zip(words[start:end], commands[start:end], strict=True):
                if word in structure.queries:
                    evidence = [tuple(counts[reading] for reading in group) for group in structure.report_groups]
                    winners = tuple(scores.index(max(scores)) if max(scores) >= structure.dominance
                                    and scores.count(max(scores)) == 1 else -1 for scores in evidence)
                    context.append((structure.queries.index(word), winners, command))
                counts[word] += 1
            blocks.append(context)
        records.append((blocks, payout))
    return records


def payoff_error(design, payouts):
    """Compare nonnegative hit and completion models outside their fitting fold."""
    penalty = .01 * np.eye(2)
    losses = []
    for fold in (0, 1):
        source, target = design[fold::2], payouts[fold::2]
        cross = source.T @ target
        gram = source.T @ source + penalty
        weights = np.linalg.solve(gram, cross)
        if min(weights) < 0.:
            axis = np.maximum(cross, 0.) / gram.diagonal()
            detected = axis * np.maximum(cross, 0.)
            column = int(np.argmax(detected))
            weights = np.zeros(2)
            weights[column] = axis[column]
        errors = design[1-fold::2] @ weights - payouts[1-fold::2]
        losses.extend(errors ** 2)
    return float(np.mean(losses))


def ranking(history, candidates, floor):
    payouts = np.asarray([(payout - floor) / (1. - floor) for _, payout in history])
    predicted = np.empty((len(history), 2))
    results = []
    for assignments, labels in candidates:
        for i, (context, _) in enumerate(history):
            hits, complete = 0, 0
            for block in context:
                matched = 0
                for query, winners, action in block:
                    group = assignments[query]
                    tone = winners[group]
                    matched += tone >= 0 and labels[group][tone] == action
                hits += matched
                complete += bool(block) and matched == len(block)
            decisions_per_episode = sum(map(len, context))
            predicted[i] = hits / max(1, decisions_per_episode), complete / max(1, len(context))
        results.append(-payoff_error(predicted, payouts))
    return results
