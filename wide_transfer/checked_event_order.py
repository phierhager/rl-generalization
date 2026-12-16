"""Infer event-delimited ordered report contexts from public scout histories."""

from collections import Counter
from dataclasses import dataclass
from itertools import permutations

from wide_transfer.history_return_contrast_development import unwrap


@dataclass(frozen=True)
class OrderedReports:
    start: int
    commit: int
    labels: tuple[int, ...]

    def decisions(self, words):
        active, label = False, None
        for index, observation in enumerate(words):
            word = unwrap(observation)
            if word == self.start:
                active, label = True, None
            elif word == self.commit:
                if active and label is not None:
                    yield index, label
                active, label = False, None
            elif active and label is None and word in self.labels:
                label = word


def frames(episodes, opener, closer):
    blocks = []
    for episode in episodes:
        edges = [i for i, word in enumerate(episode) if word in (opener, closer)]
        roles = [episode[i] for i in edges]
        if len(edges) < 6 or any(a == b for a, b in zip(roles[:-1], roles[1:], strict=True)):
            return ()
        blocks.extend(episode[left + 1:right] for left, right in zip(edges[:-1], edges[1:], strict=True)
                      if episode[left] == opener)
    return tuple(blocks)


def motifs(windows, common):
    return {tuple(word for word in window if word in common) for window in windows}


def infer(histories):
    """Require stable delimiters and repeated ordered motifs on held-back scout resets."""
    sampled = [tuple(unwrap(word) for word in words[:len(commands)]) for words, commands, _ in histories]
    if len(sampled) < 6 or any(not words for words in sampled):
        return None
    idle = Counter(word for words in sampled for word in words).most_common(1)[0][0]
    episodes = [tuple(word for word in words if word != idle) for words in sampled]
    counts = list(map(Counter, episodes))
    anchors = [word for word in counts[0] if all(3 <= count[word] <= 18 for count in counts)]
    if len(anchors) > 16:
        return None
    first, second = episodes[::2], episodes[1::2]
    candidates = []
    for opener, closer in permutations(anchors, 2):
        training = frames(first, opener, closer)
        validation = frames(second, opener, closer)
        if not training or not validation:
            continue
        common = {word for word in training[0] if all(frame.count(word) == 1 for frame in training)}
        if not 2 <= len(common) <= 4:
            continue
        fitted = motifs(training, common)
        checked = motifs(validation, common)
        if (len(fitted) == len(common) and {pattern[0] for pattern in fitted} == common
                and checked == fitted):
            candidates.append((len(training) + len(validation), len(common), opener, closer, tuple(sorted(common))))
    if candidates:
        _, _, opener, closer, labels = max(candidates)
        return OrderedReports(opener, closer, labels)
    return None


class OrderedPolicy:
    guards, table = {}, {}

    def __init__(self, structure, binding, reference):
        self.structure, self.reference = structure, reference
        self.actions = dict(zip(structure.labels, binding, strict=True))
        self.fallback, self.representation = reference.fallback, self

    def start(self, observation):
        return self.update(False, None, self.reference.representation.start(observation), observation)

    def advance(self, state, command, observation):
        active, label, _, context = state
        reference = self.reference.representation.advance(context, command, observation)
        return self.update(active, label, reference, observation)

    def update(self, active, label, context, observation):
        word = unwrap(observation)
        if word == self.structure.start:
            return True, None, None, context
        if word == self.structure.commit:
            return False, None, label if active else None, context
        if active and label is None and word in self.actions:
            label = word
        return active, label, None, context

    def action(self, state, remaining, abort=False):
        _, _, label, context = state
        if abort:
            return self.fallback
        if label is not None:
            return self.actions[label]
        return self.reference.action(context, remaining)
