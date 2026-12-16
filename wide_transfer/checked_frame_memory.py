"""Discover event frames and compare one-readout and composed memory policies."""

from collections import Counter
from dataclasses import dataclass
from itertools import combinations, permutations, product
from random import Random
from statistics import mean

from wide_transfer.history_return_contrast_development import unwrap


@dataclass(frozen=True)
class Frame:
    opener: int
    commit: int
    slots: tuple[tuple[int, ...], ...]
    consuming: bool

    def update(self, pending, word, mode):
        if word == self.opener:
            return (), None
        if pending is None:
            return None, None
        if word != self.commit:
            if any(word in slot for slot in self.slots):
                pending = (*pending, word)
            return pending, None
        if not pending:
            return pending, None
        if mode == 'oldest':
            return pending[1:], (pending[0],)
        if mode == 'newest':
            return pending[:-1], (pending[-1],)
        if mode == 'joint':
            return None, pending if len(pending) == len(self.slots) else None
        edge = 0 if mode == 'first' else -1
        return pending if self.consuming else None, (pending[edge],)



def windows(paths, opener, commit):
    result = []
    for path in paths:
        heads = [index for index, word in enumerate(path) if word == opener]
        if len(heads) < 3 or heads[0] != 0:
            return ()
        frames = [path[start+1:end] for start, end in zip(heads, (*heads[1:], len(path)), strict=True)]
        if not all(frame and frame[-1] == commit for frame in frames):
            return ()
        result.extend(frames)
    return tuple(result)


def slots(frames, commit):
    if any(frame.count(commit) != 1 for frame in frames):
        return ()
    widths = {len(frame) - 1 for frame in frames}
    if len(widths) != 1 or not 2 <= next(iter(widths)) <= 3:
        return ()
    return tuple(tuple(sorted(set(values))) for values in zip(*(frame[:-1] for frame in frames), strict=True))


def balanced(frame, commit):
    count = 0
    for word in frame:
        count += -1 if word == commit else 1
        if not 0 <= count <= 4:
            return False
    return count == 0 and frame.count(commit) >= 2


def infer(histories):
    """Require the event schema to reproduce on a separate half of the scouts."""
    episodes = [tuple(unwrap(word) for word in words[:len(actions)]) for words, actions, _ in histories]
    if len(episodes) < 6 or not all(episodes):
        return None
    idle, _ = Counter(word for path in episodes for word in path).most_common(1)[0]
    episodes = [tuple(word for word in path if word != idle) for path in episodes]
    counts = list(map(Counter, episodes))
    anchors = [word for word, n in counts[0].items() if 3 <= n <= 32 and all(c[word] == n for c in counts)]
    if len(anchors) > 12:
        return None
    found = []
    for opener, commit in permutations(sorted(anchors), 2):
        first = windows(episodes[::2], opener, commit)
        second = windows(episodes[1::2], opener, commit)
        if not first or not second:
            continue
        if all(balanced(window, commit) for window in first + second):
            vocabularies = [{word for window in group for word in window if word != commit} for group in (first, second)]
            vocabulary = vocabularies[0]
            if vocabulary == vocabularies[1] and 2 <= len(vocabulary) <= 4:
                found.append(Frame(opener, commit, (tuple(sorted(vocabulary)),), True))
            continue
        chart, check = slots(first, commit), slots(second, commit)
        if (chart and chart == check and all(len(slot) == 2 for slot in chart)
                and len(set().union(*map(set, chart))) == sum(map(len, chart))):
            found.append(Frame(opener, commit, chart, False))
    return found[0] if len(found) == 1 else None


@dataclass(frozen=True)
class Program:
    mode: str
    rule: tuple[tuple[tuple[int, ...], int], ...]


class Controller:
    guards, table = {}, {}

    def __init__(self, reference, frame, program):
        self.reference, self.frame, self.mode = reference, frame, program.mode
        self.actions = dict(program.rule)
        self.fallback, self.representation = reference.fallback, self

    def start(self, observation):
        pending, cue = self.frame.update(None, unwrap(observation), self.mode)
        return pending, cue, self.reference.representation.start(observation)

    def advance(self, state, action, observation):
        pending, _, reference = state
        pending, cue = self.frame.update(pending, unwrap(observation), self.mode)
        return pending, cue, self.reference.representation.advance(reference, action, observation)

    def action(self, state, remaining, abort=False):
        if abort:
            return self.fallback
        _, cue, reference = state
        action = self.actions.get(cue)
        return action if action is not None else self.reference.action(reference, remaining)


def bank(frame, commands, reference_action, composed, seed):
    productive = tuple(action for action in commands if action != reference_action)
    if not productive:
        return ()
    options = []
    if not frame.consuming and composed:
        contexts = tuple(product(*frame.slots))
        for pair in combinations(productive, 2):
            for left in combinations(range(len(contexts)), len(contexts)//2):
                actions = tuple(pair[index not in left] for index in range(len(contexts)))
                options.append(Program('joint', tuple(zip(contexts, actions, strict=True))))
    else:
        modes = ('oldest', 'newest') if composed else ('first', 'last')
        for mode, vocabulary in zip(modes, (frame.slots[0], frame.slots[-1]), strict=True):
            contexts = tuple((word,) for word in vocabulary)
            for actions in permutations(productive, len(contexts)):
                options.append(Program(mode, tuple(zip(contexts, actions, strict=True))))
    Random(f'{seed}:frame-memory-bank').shuffle(options)
    return tuple(options)


def requests(frame, words, commands, mode):
    pending = None
    for word, action in zip(words[:len(commands)], commands, strict=True):
        pending, context = frame.update(pending, unwrap(word), mode)
        if context is not None:
            yield context, action


class Search:
    """Rank return-relevant binding alternatives with their protected payoff traces."""

    def __init__(self, frame, programs, floor):
        self.frame, self.programs = frame, programs
        self.margin = (1 - floor) * .02
        self.payouts, self.matches = [], []
        self.queried = {program: [] for program in programs}
        self.rules = tuple(dict(program.rule) for program in programs)
        self.modes = tuple(sorted({program.mode for program in programs}))

    def observe(self, history, program=None):
        words, commands, payout = history
        columns = {mode: tuple(requests(self.frame, words, commands, mode)) for mode in self.modes}
        self.matches.append(tuple(sum(rule.get(context) == action for context, action in columns[p.mode])
                                  for p, rule in zip(self.programs, self.rules, strict=True)))
        self.payouts.append(payout)
        if program is not None:
            self.queried[program].append(payout)

    def order(self):
        comparisons = [(self.matches[lo], self.matches[hi])
                       for lo, low in enumerate(self.payouts) for hi, high in enumerate(self.payouts)
                       if high - low > self.margin]
        scores = [sum(2 if low[i] > high[i] else low[i] == high[i] for low, high in comparisons)
                  for i in range(len(self.programs))]
        return sorted(range(len(self.programs)), key=scores.__getitem__)

    def query(self):
        order = self.order()
        index = next((i for i in order if not self.queried[self.programs[i]]), order[0])
        return self.programs[index]

    def nominate(self, floor):
        positive = [program for program, outcomes in self.queried.items() if outcomes and max(outcomes) > floor]
        return max(positive, key=lambda program: mean(self.queried[program])) if positive else None
