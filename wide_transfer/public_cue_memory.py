"""Propose persistent feedback from transient alternatives in public histories."""

from collections import Counter, defaultdict
from itertools import combinations, permutations
from statistics import mean


TAG = 'retained_public_cue'
MAX_LABELS, MIN_CHECKED = 32, 12
MAX_MASS, MAX_NEIGHBOR_DISAGREEMENT, PAIR_LIMIT = .22, .45, 3


def neighborhoods(paths):
    counts = Counter()
    before, after = defaultdict(Counter), defaultdict(Counter)
    for path in paths:
        counts.update(path)
        for left, right in zip(path[:-1], path[1:], strict=True):
            after[left][right] += 1
            before[right][left] += 1
    return counts, before, after


def variation(first, second):
    left, right = first.total(), second.total()
    if not left or not right:
        return 1.
    return .5 * sum(abs(first[key] / left - second[key] / right) for key in first.keys() | second.keys())


def agreement(first, second, evidence):
    counts, before, after = evidence
    if min(counts[first], counts[second]) < MIN_CHECKED:
        return 1.
    return .5 * (variation(before[first], before[second]) + variation(after[first], after[second]))


def cue_pairs(paths):
    """Nominate pairs on one cohort and check their temporal roles on another."""
    train, held = (neighborhoods(paths[offset::2]) for offset in (0, 1))
    counts, incoming, outgoing = train
    if not 2 <= len(counts) <= MAX_LABELS:
        return ()
    total = counts.total()
    eligible = sorted(word for word, count in counts.items()
                      if MIN_CHECKED <= count < MAX_MASS * total and incoming[word] and outgoing[word])
    ranked = []
    for first, second in combinations(eligible, 2):
        dissimilarity = agreement(first, second, train)
        if dissimilarity > MAX_NEIGHBOR_DISAGREEMENT or agreement(first, second, held) > MAX_NEIGHBOR_DISAGREEMENT:
            continue
        burden = (counts[first] + counts[second]) / total
        repeat = mean(outgoing[word][first] + outgoing[word][second] for word in (first, second))
        score = dissimilarity + burden + repeat / (counts[first] + counts[second])
        ranked.append((score, first, second))
    return tuple((first, second) for _, first, second in sorted(ranked)[:PAIR_LIMIT])


def proposals(pairs, commands, remember, *, shared_binding=False):
    alternatives = tuple((command, command) for command in commands) if shared_binding else tuple(permutations(commands, 2))
    for labels in pairs:
        for action in alternatives:
            yield labels, action, remember, None
            for gap in commands:
                if gap not in action:
                    yield labels, action, remember, gap


class Policy:
    """Apply a chosen binding and retreat to the reference on unrecognized histories."""

    guards, table = {}, {}

    def __init__(self, reference, specification, evidence):
        labels, actions, self.remember, self.gap = specification
        self.bindings = dict(zip(labels, actions, strict=True))
        self.reference, self.fallback, self.evidence = reference, reference.fallback, evidence
        self.representation = self

    def reading(self, observation):
        return observation[0] if self.evidence else observation

    def start(self, observation):
        word = self.reading(observation)
        return self.reference.representation.start(word), self.bindings.get(word), 0

    def advance(self, context, executed, observation):
        baseline, held, age = context
        word = self.reading(observation)
        baseline = self.reference.representation.advance(baseline, executed, word)
        if word in self.bindings:
            return baseline, self.bindings[word], 0
        return baseline, held if self.remember else None, age + 1

    def action(self, context, remaining, abort=False):
        if abort:
            return self.fallback
        baseline, action, age = context
        if action is None:
            return self.reference.action(baseline, remaining)
        return self.gap if self.gap is not None and age % 2 else action
