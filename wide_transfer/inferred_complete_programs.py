"""Nominate executable programs using only fitted public readbacks and returns."""

from dataclasses import astuple
from itertools import permutations, product
from random import Random
from statistics import mean

from wide_transfer import envelope_learner, evidence_selected_control, interventional_motion
from wide_transfer import sparse_command_readback as readbacks


TAG = 'inferred_complete_program'
SCOUT, CONFIRM, FINALISTS = 8, 3, 3
MIN_GAIN, TARGET = .20, .80
MAX_COMMANDS, MAX_PROGRAMS = 4, 72


def word(observation):
    return observation[0] if isinstance(observation, tuple) else observation


def trace(trial):
    words, commands = evidence_selected_control.words_and_commands(trial, include_terminal=True)
    return words[:-1], commands


def model(trials, commands, fallback, seed):
    if len(commands) > MAX_COMMANDS or trials.available() < SCOUT + CONFIRM:
        return None
    actor = envelope_learner.DeadlineController(interventional_motion.Uniform(commands, fallback, f'{seed}:readback'))
    records = trials.gather(actor, SCOUT, 'inferred_program_readback')
    if len(records) != SCOUT:
        return None
    histories = tuple(trace(trial) for trial, _ in records)
    supported = [layout for fit in (readbacks.fit_mask, readbacks.fit_affine)
                 if (layout := readbacks.checked_fit(histories, commands, fit)) is not None]
    return supported[0] if len(supported) == 1 else None


class Policy:
    guards, table = {}, {}

    def __init__(self, layout, plan, transform, idle, fallback):
        self.layout, self.plan, self.transform = layout, tuple(plan), transform
        self.idle, self.fallback, self.representation = idle, fallback, self
        self.mask = isinstance(layout, readbacks.MaskReadback)
        self.commands = tuple(command for command, _ in sorted(layout.bits, key=lambda item: item[1])) if self.mask else ()
        self.permutations = tuple(permutations(range(layout.stages))) if self.mask else ()
        self.responses = {} if self.mask else dict(layout.responses)

    def start(self, observation):
        return self.advance((None, None, None, False), self.fallback, observation)

    def advance(self, state, command, observation):
        site, anchor, opening, invalid = state
        reading = word(observation)
        if invalid or type(reading) is not int:
            return None, None, None, True
        if self.mask:
            if reading == self.layout.idle:
                return None, None, None, False
            if reading < self.layout.offset:
                return None, None, None, True
            context, stage, mask = self.layout.decode(reading)
            return (context, stage), None, None, mask.bit_count() != stage
        if site is not None and site[1] == 0:
            opening = command
        if reading == self.layout.idle:
            return None, anchor, opening, False
        if anchor is None:
            return (reading, 0), reading, None, False
        response = self.responses.get(opening)
        valid = response is not None and reading == self.layout.scale * anchor + response
        return (anchor, 1), None, None, not valid

    def action(self, state, _remaining, abort=False):
        site, _, _, invalid = state
        if abort or invalid:
            return self.fallback
        if site is None:
            return self.idle
        context, stage = site
        if self.transform == 0:
            return self.plan[stage]
        size = len(self.permutations)
        first, second = divmod(context % (size * size), size)
        people, order = (first, second) if self.transform == 1 else (second, first)
        person = self.plan[self.permutations[order][stage]]
        return self.commands[self.permutations[people].index(person)]

    def contradiction(self, state, command, outcome):
        return not outcome.done and self.advance(state, command, outcome.observation)[3]

    @property
    def specification(self):
        tag = 'mask' if self.mask else 'affine'
        return tag, astuple(self.layout), self.plan, self.transform, self.idle

    def record(self):
        return dict(specification=self.specification, fallback=self.fallback)


def restore(specification, fallback):
    kind, data, plan, transform, idle = specification
    if kind == 'mask':
        idle_word, stages, offset, bits = data
        layout = readbacks.MaskReadback(idle_word, stages, offset, tuple(map(tuple, bits)))
    elif kind == 'affine':
        idle_word, scale, responses = data
        layout = readbacks.AffineReadback(idle_word, scale, tuple(map(tuple, responses)))
    else:
        raise ValueError('unrecognized learned readback')
    return Policy(layout, plan, transform, idle, fallback)


def bank(layout, commands, idle, fallback, random):
    if isinstance(layout, readbacks.AffineReadback):
        recipes = [(plan, 0) for plan in product(commands, repeat=2)]
    else:
        recipes = [(plan, 0) for plan in permutations(commands, layout.stages)]
        if layout.stages == len(commands):
            recipes.extend((plan, order) for plan, order in product(permutations(range(layout.stages)), (1, 2)))
    random.shuffle(recipes)
    return [Policy(layout, plan, orientation, idle, fallback) for plan, orientation in recipes[:MAX_PROGRAMS]]


def sample(trials, policy, stage):
    receipt = trials.sample(envelope_learner.DeadlineController(policy), stage)
    if receipt is None:
        return None
    trial, value = receipt
    if not policy.layout.agrees((trace(trial),)):
        return None
    return (value - trials.floor) / (1. - trials.floor)


def select(trials, reference, commands, idle, seed, layout, observed):
    candidates = bank(layout, commands, idle, reference.fallback, Random(f'{seed}:inferred-program'))
    scores = []
    for actor in candidates:
        if trials.available() <= CONFIRM:
            break
        result = sample(trials, actor, 'inferred_program_sweep')
        if result is None:
            return None, dict(status='readback_declined_in_use', explored=len(scores))
        scores.append((result, actor))
        observed.append((result, actor.specification))
        if result >= TARGET:
            verification = [sample(trials, actor, 'inferred_program_screen') for _ in range(CONFIRM)]
            if any(score is None for score in verification):
                return None, dict(status='readback_declined_in_use', explored=len(scores))
            if mean(verification) >= TARGET:
                return actor, dict(status='target', explored=len(scores), confirmed=mean(verification))
    for _, actor in sorted(scores, key=lambda option: -option[0])[:FINALISTS]:
        if trials.available() < CONFIRM:
            break
        verification = [sample(trials, actor, 'inferred_program_screen') for _ in range(CONFIRM)]
        if any(score is None for score in verification):
            return None, dict(status='readback_declined_in_use', explored=len(scores))
        if mean(verification) >= MIN_GAIN:
            return actor, dict(status='gain', explored=len(scores), confirmed=mean(verification))
    return None, dict(status='gain_declined', explored=len(scores))


def nominate(trials, reference, commands, idle, seed):
    if idle not in commands:
        return None, dict(status='idle_command_unavailable', explored=0)
    layout = model(trials, commands, reference.fallback, seed)
    if layout is None:
        return None, dict(status='readback_declined', explored=0)
    return select(trials, reference, commands, idle, seed, layout, [])
