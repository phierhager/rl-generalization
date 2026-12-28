"""Test binary report contrasts with and without state updated by executed commands."""

from itertools import combinations, product
from random import Random

from wide_transfer import checked_frame_memory as framed
from wide_transfer.history_return_contrast_development import unwrap


STATIC = 'joint'
TOGGLE_LOW, TOGGLE_HIGH = 'toggle_lower_command', 'toggle_higher_command'
TOGGLES = TOGGLE_LOW, TOGGLE_HIGH


def bank(frame, commands, reference_action, composed, seed, *, register):
    if frame.consuming:
        return framed.bank(frame, commands, reference_action, composed, seed)

    productive = tuple(sorted(set(commands) - {reference_action}))
    modes = (STATIC, *TOGGLES) if register else (STATIC,)
    contexts = tuple(product(*frame.slots))
    n = len(frame.slots)
    pairs = tuple(combinations(productive, 2))
    options = []
    random = Random(f'{seed}:binary-frame-bank')
    for size in range(n, 0, -1):
        group = []
        for indexes in combinations(range(n), size):
            contrast = tuple(sum(context[i] == frame.slots[i][1] for i in indexes) % 2 for context in contexts)
            for pair, offset, mode in product(pairs, (0, 1), modes):
                rule = tuple((context, pair[bit ^ offset]) for context, bit in zip(contexts, contrast, strict=True))
                group.append(framed.Program(mode, rule))
        random.shuffle(group)
        options.extend(group)
    return tuple(options)


class Binding:
    def __init__(self, mode, choices):
        self.choices = choices
        self.commands = tuple(sorted(set(choices.values())))
        self.toggle = self.commands[TOGGLES.index(mode)] if mode in TOGGLES else None

    def select(self, cue, latch):
        action = self.choices.get(cue)
        if action is None or not latch:
            return action
        low, high = self.commands
        return high if action == low else low

    def advance(self, latch, command):
        return latch ^ (self.toggle is not None and self.toggle == command)

    def matches(self, commitments):
        latch = matches = 0
        for cue, command in commitments:
            matches += self.select(cue, latch) == command
            latch = self.advance(latch, command)
        return matches


class ActionController:
    guards, table = {}, {}

    def __init__(self, reference, frame, program):
        self.reference, self.frame = reference, frame
        self.binding = Binding(program.mode, dict(program.rule))
        self.fallback, self.representation = reference.fallback, self

    def start(self, observation):
        word = unwrap(observation)
        pending, cue = self.frame.update(None, word, STATIC)
        return pending, cue, word == self.frame.commit, 0, self.reference.representation.start(observation)

    def advance(self, state, command, observation):
        pending, _, committed, latch, reference = state
        if committed:
            latch = self.binding.advance(latch, command)
        word = unwrap(observation)
        pending, cue = self.frame.update(pending, word, STATIC)
        reference = self.reference.representation.advance(reference, command, observation)
        return pending, cue, word == self.frame.commit, latch, reference

    def action(self, state, remaining, abort=False):
        if abort:
            return self.fallback
        _, cue, _, latch, reference = state
        action = self.binding.select(cue, latch)
        return action if action is not None else self.reference.action(reference, remaining)


def controller(reference, frame, program):
    if frame.consuming:
        return framed.Controller(reference, frame, program)
    return ActionController(reference, frame, program)


def commitments(frame, words, commands):
    pending = None
    for observation, command in zip(words[:len(commands)], commands, strict=True):
        word = unwrap(observation)
        pending, cue = frame.update(pending, word, STATIC)
        if word == frame.commit:
            yield cue, command


class ActionSearch(framed.Search):
    def __init__(self, frame, programs, floor):
        super().__init__(frame, programs, floor)
        self.bindings = tuple(Binding(p.mode, rule) for p, rule in zip(programs, self.rules, strict=True))

    def observe(self, history, program=None):
        words, commands, payout = history
        decisions = tuple(commitments(self.frame, words, commands))
        self.matches.append(tuple(binding.matches(decisions) for binding in self.bindings))
        self.payouts.append(payout)
        if program is not None:
            self.queried[program].append(payout)


def search(frame, programs, floor):
    method = framed.Search if frame.consuming else ActionSearch
    return method(frame, programs, floor)
