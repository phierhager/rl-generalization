"""Learn complete commitment programs from protected terminal returns."""

from collections import defaultdict
from functools import cache
from itertools import permutations, product
from random import Random
from statistics import mean

import numpy as np
from scipy.sparse import csr_matrix

from wide_transfer import envelope_learner, evidence_selected_control
from wide_transfer.live_selective_serial_recovery_external_tasks import COMMANDS, NATIVE, RELAY, PublicCribbage
from wide_transfer.scope_monitor_tasks import KEEP


MODE = 'complete_program_return'
QUERIES, SCREEN = 18, 3
SCREEN_GAIN, SHORT_GAIN, SWITCH_GAIN, SHRINKAGE = .20, .80, .02, .08
ASSIGNMENTS = tuple(permutations(range(4)))
PROGRAMS = {RELAY: ASSIGNMENTS, NATIVE: tuple(product(range(3), repeat=2))}
GROUPS = {RELAY: 5 * 24 * 24, NATIVE: 192}
LOTS = {RELAY: 7, NATIVE: 12}


def unwrap(word):
    return word[0] if isinstance(word, tuple) else word


def reading(family, word):
    if type(word) is not int or word == 0:
        return None
    if family == RELAY and 1 <= word <= 16 * 4 * GROUPS[RELAY]:
        descriptor, stage = divmod((word - 1) // 16, 4)
        return descriptor, stage
    if family == NATIVE:
        if 1 <= word <= 192:
            return word - 1, 0
        if 200 <= word < 200 + 4 * 192:
            return (word - 200) // 4, 1
    return None


def groups(family, aligned):
    return 5 if family == RELAY and aligned else GROUPS[family]


def index(family, descriptor, aligned):
    return descriptor // (24 * 24) if family == RELAY and aligned else descriptor


@cache
def turn(family, descriptor, stage, program, aligned):
    plan = PROGRAMS[family][program]
    if family == NATIVE:
        return PublicCribbage.options[plan[stage]]
    if aligned:
        people, legs = divmod(descriptor % (24 * 24), 24)
        person = plan[ASSIGNMENTS[legs][stage]]
        return COMMANDS[ASSIGNMENTS[people].index(person)]
    return COMMANDS[plan[stage]]


class Program:
    guards, table = {}, {}

    def __init__(self, family, aligned, default, assignment, fallback):
        self.family, self.aligned, self.default = family, aligned, default
        self.assignment = dict(assignment)
        self.fallback, self.representation = fallback, self

    def start(self, observation):
        return reading(self.family, unwrap(observation))

    def advance(self, _previous, _command, observation):
        return self.start(observation)

    def chosen(self, descriptor):
        return self.assignment.get(index(self.family, descriptor, self.aligned), self.default)

    def action(self, state, _remaining, abort=False):
        if abort:
            return self.fallback
        if state is None:
            return KEEP
        descriptor, stage = state
        return turn(self.family, descriptor, stage, self.chosen(descriptor), self.aligned)

    def contradiction(self, _state, _command, outcome):
        word = unwrap(outcome.observation)
        return not outcome.done and word != 0 and reading(self.family, word) is None

    def specification(self, service_tag):
        payload = self.family, self.aligned, self.default, tuple(sorted(self.assignment.items()))
        return (((service_tag, MODE, payload), ()),)

    def record(self):
        return dict(program=self.specification(MODE), fallback=self.fallback)


def episode(trials, actor, stage):
    receipt = trials.sample(envelope_learner.DeadlineController(actor), stage)
    if receipt is None:
        return None
    trial, score = receipt
    words, commands = evidence_selected_control.words_and_commands(trial, include_terminal=True)
    choices, descriptor, stage = [], None, 0
    stages = len(PROGRAMS[actor.family][0])
    for word, command in zip(words[:-1], commands, strict=True):
        view = reading(actor.family, word)
        if actor.action(view, 0) != command:
            return None
        if view is None:
            if word != 0:
                return None
            continue
        observed, position = view
        if position != stage or (stage and observed != descriptor):
            return None
        if stage == 0:
            descriptor = observed
            choices.append((index(actor.family, descriptor, actor.aligned), actor.chosen(descriptor)))
        stage = (stage + 1) % stages
    if stage or len(choices) != LOTS[actor.family]:
        return None
    return choices, (score - trials.floor) / (1. - trials.floor)


def estimate(history, group_count, program_count):
    rows, columns, outputs = [], [], []
    for row, (choices, reward) in enumerate(history):
        rows.extend([row] * len(choices))
        columns.extend(group * program_count + program for group, program in choices)
        outputs.append(reward)
    if len({len(choices) for choices, _ in history}) != 1:
        raise ValueError('complete-program trials must contain the same number of lots')
    weight = 1. / len(history[0][0])
    design = csr_matrix((np.full(len(rows), weight), (rows, columns)), shape=(len(history), group_count * program_count))
    kernel = (design @ design.T).toarray()
    kernel.flat[::len(history) + 1] += SHRINKAGE
    center = mean(outputs)
    weights = center + design.T @ np.linalg.solve(kernel, np.asarray(outputs) - center)
    return weights.reshape((group_count, program_count))


def acquire(trials, reference, family, aligned, seed):
    number, count = len(PROGRAMS[family]), groups(family, aligned)
    random = Random(f'{seed}:complete-program-assignment')
    budget = number + SCREEN
    if trials.available() < budget:
        return None, dict(status='budget', sweeps=0, contrasts=0, measured=())
    history, sweeps = [], []

    def check(actor, stage):
        item = episode(trials, actor, stage)
        if item is None:
            return False
        history.append(item)
        return True

    def actor(program, assignment=()):
        return Program(family, aligned, program, assignment, reference.fallback)

    order = list(range(number))
    random.shuffle(order)
    for program in order:
        if not check(actor(program), 'complete_program_sweep'):
            return None, dict(status='scope', sweeps=len(sweeps), contrasts=0, measured=())
        sweeps.append((program, history[-1][1]))
    best = max(sweeps, key=lambda entry: (entry[1], -entry[0]))[0]
    constant = actor(best)
    for _ in range(SCREEN):
        if not check(constant, 'complete_program_confirmation'):
            return None, dict(status='scope', sweeps=number, contrasts=0, measured=())
    confirmed = mean(score for _, score in history[-SCREEN:])
    # A successful complete program can proceed directly to the separate admission audit.
    if confirmed >= SHORT_GAIN or trials.available() < QUERIES + 2 * SCREEN:
        result = constant if confirmed >= SCREEN_GAIN else None
        return result, dict(status='sweep', sweeps=number, contrasts=0, measured=(('constant', confirmed),))

    for _ in range(QUERIES):
        assignments = ((group, random.randrange(number)) for group in range(count))
        if not check(actor(best, assignments), 'complete_program_contrast'):
            return None, dict(status='scope', sweeps=number, contrasts=0, measured=())
    values = estimate(history, count, number)
    variant = actor(best, ((group, int(choice)) for group, choice in enumerate(np.argmax(values, axis=1))
                           if values[group, choice] >= values[group, best] + SWITCH_GAIN))
    alternatives = {'constant': constant, 'contextual': variant}
    results = defaultdict(list)
    for _ in range(SCREEN):
        order = list(alternatives)
        random.shuffle(order)
        for name in order:
            if not check(alternatives[name], 'complete_program_selection'):
                return None, dict(status='scope', sweeps=number, contrasts=QUERIES, measured=())
            results[name].append(history[-1][1])
    measured = {name: mean(scores) for name, scores in results.items()}
    selected = 'contextual' if measured['contextual'] >= measured['constant'] + SWITCH_GAIN else 'constant'
    return (alternatives[selected] if measured[selected] >= SCREEN_GAIN else None), dict(
        status=selected, sweeps=number, contrasts=QUERIES, measured=tuple(sorted(measured.items())))
