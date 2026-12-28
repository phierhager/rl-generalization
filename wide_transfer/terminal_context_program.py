"""Discover and compose decisions from several separately observed context fields."""

from dataclasses import astuple, dataclass
from itertools import combinations, product
from statistics import mean

from wide_transfer import evidence_selected_control as discovery


TAG = 'compiled_terminal_context'
SCREEN_CHECKS, MINIMUM_GAIN = 6, .80


@dataclass(frozen=True)
class Frame:
    period: int
    fields: tuple
    commit: int


def identify(histories):
    if len(histories) < 12 or len({len(words) for words, _ in histories}) != 1:
        return None
    size = len(histories[0][0])
    for period in range(3, min(36, size // 3) + 1):
        if size % period:
            continue
        folds = [tuple(frozenset(word for words, _ in histories[i::2] for word in words[phase::period])
                       for phase in range(period)) for i in (0, 1)]
        if folds[0] != folds[1] or any(len(options) > 2 for options in folds[0]):
            continue
        vocabulary = folds[0]
        fields = tuple((phase, tuple(sorted(options))) for phase, options in enumerate(vocabulary) if len(options) == 2)
        markers = [phase for phase, options in enumerate(vocabulary) if len(options) == 1 and vocabulary.count(options) == 1]
        if len(markers) == 1 and 2 <= len(fields) <= 3 and fields[-1][0] < markers[0]:
            alphabet = [word for _, values in fields for word in values]
            if len(set(alphabet)) == len(alphabet) and all(sum(word in words for words in vocabulary) == 1 for word in alphabet):
                return Frame(period, fields, markers[0])
    return None


def functions(fields, mode):
    states = tuple(range(2**fields))
    degree = dict(constant=0, marginal=1, interaction=fields)[mode]
    for size in range(degree + 1):
        for indices in combinations(range(fields), size):
            mask = sum(1 << index for index in indices)
            for polarity in (0, 1):
                yield tuple(((mask & state).bit_count() % 2) ^ polarity for state in states)
    if mode == 'interaction':
        yield from product((0, 1), repeat=len(states))


def bank(frame, commands, idle, mode):
    tables = dict.fromkeys(functions(len(frame.fields), mode))
    program = {}
    for table in tables:
        for pair in combinations((action for action in commands if action != idle), 2):
            binding = tuple(pair[index] for index in table)
            program[binding] = (((TAG, mode, (astuple(frame), idle, binding)), ()),)
    return tuple(program.values())


class Controller:
    guards, table = {}, {}

    def __init__(self, reference, specification, evidence):
        layout, self.idle, self.binding = specification
        self.frame = Frame(*layout)
        self.fallback, self.representation, self.evidence = reference.fallback, self, evidence
        self.fields = {phase: (1 << i, words) for i, (phase, words) in enumerate(self.frame.fields)}
        self.full = (1 << len(self.fields)) - 1
        self.offers = dict(enumerate(tuple(dict.fromkeys(self.binding))))

    def start(self, observation):
        return self.collect(observation, 0, 0, 0)

    def advance(self, context, _command, observation):
        time, bits, available = context
        time += 1
        return self.collect(observation, time, bits, available) if time % self.frame.period else self.collect(observation, time, 0, 0)

    def collect(self, observation, time, bits, available):
        phase = time % self.frame.period
        if phase in self.fields:
            flag, choices = self.fields[phase]
            word = observation[0] if self.evidence else observation
            if word in choices:
                available |= flag
                if word == choices[1]:
                    bits |= flag
        return time, bits, available

    def action(self, context, _remaining, abort=False):
        if abort:
            return self.fallback
        time, bits, available = context
        return self.binding[bits] if available == self.full and time % self.frame.period == self.frame.commit else self.idle


def restore(reference, _horizon, rules, *, evidence=False):
    return discovery.base.DeadlineController(Controller(reference, rules[0][0][2], evidence))


def select(trials, reference, options):
    examined = 0
    floor = trials.floor + MINIMUM_GAIN * (1. - trials.floor)
    for rules in options:
        if trials.available() < SCREEN_CHECKS or not trials.clean:
            break
        controller = restore(reference, trials.span - 1, rules, evidence=True)
        examined += 1
        result = trials.sample(controller, 'terminal_context_first')
        if result is None:
            break
        if result[1] < floor:
            continue
        confirmations = trials.gather(controller, SCREEN_CHECKS - 1, 'terminal_context_confirmation')
        if len(confirmations) == SCREEN_CHECKS - 1 and mean((result[1], *(raw for _, raw in confirmations))) >= floor:
            return rules, examined
    return (), examined
