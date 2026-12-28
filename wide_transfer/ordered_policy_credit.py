"""Fit complete programs from pooled returns under a checked ordered readback."""

from collections import Counter
from dataclasses import dataclass
from itertools import product
from random import Random
from statistics import mean

import numpy as np
from scipy import sparse
from scipy.linalg import cho_factor, cho_solve

from wide_transfer import inferred_complete_programs as baseline
from wide_transfer import interventional_motion, ordered_public_readback
from wide_transfer.envelope_learner import DeadlineController
from wide_transfer.sparse_command_readback import checked_fit, chunks, events


TAG = 'ordered_public_program'
FIT, SCREEN, PREFIX_SCOUT = 48, 2, 2
MAX_PROGRAMS, MAX_CONTEXTS = 1024, 128
PENALTY = .022


@dataclass(frozen=True)
class Position:
    stage: int = 0
    plan: tuple = ()
    last: tuple = ()
    reading: int | None = None
    valid: bool = True


class Program:
    guards, table = {}, {}

    def __init__(self, layout, assignment, idle, fallback):
        self.layout, self.assignment = layout, assignment
        self.idle, self.fallback, self.representation = idle, fallback, self

    def start(self, observation):
        return self.advance(Position(), self.idle, observation)

    def advance(self, previous, command, observation):
        reading = baseline.word(observation)
        if not previous.valid or type(reading) is not int:
            return Position(valid=False)
        stage, plan, last = previous.stage, previous.plan, previous.last
        if previous.reading is not None:
            if stage + 1 == self.layout.length:
                stage, plan, last = 0, (), ()
            else:
                last, stage = (stage, previous.reading, command), stage + 1
        if reading == self.layout.idle:
            return Position(stage, plan, last)
        if stage == 0:
            return Position(stage, self.assignment(reading), last, reading)
        if not self.layout.accepts(*last, reading):
            return Position(valid=False)
        return Position(stage, plan, last, reading)

    def action(self, position, _remaining, abort=False):
        if abort or not position.valid:
            return self.fallback
        return self.idle if position.reading is None else position.plan[position.stage]

    def contradiction(self, position, command, result):
        return not result.done and not self.advance(position, command, result.observation).valid


class OfferedProgram(Program):
    def __init__(self, layout, default, conditional, idle, fallback):
        self.default, self.conditional = tuple(default), dict(conditional)
        super().__init__(layout, self.choose, idle, fallback)

    def choose(self, reading):
        return self.conditional.get(reading, self.default)

    @property
    def specification(self):
        layout = self.layout
        return ((layout.idle, layout.length, layout.modulus, layout.differences), self.default,
                tuple(sorted(self.conditional.items())), self.idle)

    def record(self):
        return dict(specification=self.specification, fallback=self.fallback)


def restore(specification, fallback):
    data, default, conditional, idle = specification
    idle_reading, length, modulus, differences = data
    layout = ordered_public_readback.OrderedReadback(idle_reading, length, modulus,
                                                   tuple(tuple(map(tuple, stage)) for stage in differences))
    return OfferedProgram(layout, default, [(context, tuple(plan)) for context, plan in conditional], idle, fallback)


def sparse_columns(columns, labels, scale):
    keys = np.arange(len(labels)), labels
    return sparse.csr_matrix((np.full(len(labels), scale), keys), shape=(len(labels), columns))


def features(plans, contexts, alphabet):
    count, stages = plans.shape
    anchors = np.repeat(np.arange(contexts), count)
    choices = np.tile(np.arange(count), contexts)
    actions = plans[choices]
    entries = len(anchors)
    components = [sparse_columns(contexts, anchors, .45), sparse_columns(count, choices, .70),
                  sparse_columns(entries, np.arange(entries), .45)]
    for stage in range(stages):
        components.extend((sparse_columns(alphabet, actions[:, stage], .75),
                           sparse_columns(contexts * alphabet, alphabet * anchors + actions[:, stage], .75)))
    pairs = alphabet * actions[:, :-1] + actions[:, 1:]
    alphabet_size = alphabet ** 2
    for column in pairs.T:
        components.extend((sparse_columns(alphabet_size, column, .65),
                           sparse_columns(contexts * alphabet_size, alphabet_size * anchors + column, .80)))
    keys = np.repeat(np.arange(entries), stages - 1), (alphabet_size * anchors[:, None] + pairs).ravel()
    pooled = sparse.csr_matrix((np.full(pairs.size, .60), keys), shape=(entries, contexts * alphabet_size))
    return sparse.hstack((*components, pooled), format='csr')


def predict(tapes, returns, plans, commands):
    occurrence = Counter(block[0][0] for tape in tapes for block in tape)
    common_contexts = sorted(occurrence, key=lambda reading: (-occurrence[reading], reading))[:MAX_CONTEXTS]
    contexts = {reading: index for index, reading in enumerate(common_contexts, 1)}
    policies = {plan: index for index, plan in enumerate(plans)}
    encoding = {command: index for index, command in enumerate(commands)}
    keys = np.asarray([[encoding[command] for command in plan] for plan in plans])
    basis = features(keys, len(contexts) + 1, len(commands))
    rows, columns, weights = [], [], []
    for index, tape in enumerate(tapes):
        for block in tape:
            rows.append(index)
            columns.append(len(plans) * contexts.get(block[0][0], 0) + policies[tuple(action for _, action in block)])
            weights.append(1. / len(tape))
    design = sparse.csr_matrix((weights, (rows, columns)), shape=(len(tapes), basis.shape[0])) @ basis
    covariance = (design @ design.T).toarray()
    covariance.flat[::len(tapes) + 1] += PENALTY
    center = np.mean(returns)
    accuracy = cho_solve(cho_factor(covariance), np.asarray(returns) - center)
    forecast = (center + basis @ (design.T @ accuracy)).reshape(len(contexts) + 1, len(plans))
    frequency = np.zeros(len(contexts) + 1)
    for reading, count in occurrence.items():
        frequency[contexts.get(reading, 0)] += count
    common = plans[int(np.average(forecast, axis=0, weights=frequency).argmax())]
    conditional = [(reading, plans[int(forecast[index].argmax())]) for reading, index in contexts.items()]
    return common, conditional


def readback(trials, commands, fallback, seed):
    actor = DeadlineController(interventional_motion.Uniform(commands, fallback, f'{seed}:ordered-readback'))
    scouts = trials.gather(actor, PREFIX_SCOUT, 'ordered_program_readback')
    if len(scouts) != PREFIX_SCOUT:
        return None, ()
    paths = tuple(baseline.trace(trial) for trial, _ in scouts)
    if not ordered_public_readback.compatible_layouts(paths, commands, complete=False):
        return None, ()
    scouts += trials.gather(actor, baseline.SCOUT - PREFIX_SCOUT, 'ordered_program_readback')
    if len(scouts) != baseline.SCOUT:
        return None, ()
    paths = tuple(baseline.trace(trial) for trial, _ in scouts)
    layout = checked_fit(paths, commands, ordered_public_readback.fit)
    return layout, scouts


def observe(trials, policy, purpose):
    receipt = trials.sample(DeadlineController(policy), purpose)
    if receipt is None:
        return None
    trial, value = receipt
    path = baseline.trace(trial)
    if not policy.layout.agrees((path,)):
        return None
    return path, (value - trials.floor) / (1. - trials.floor)


def fitting(trials, commands, idle, fallback, seed, layout, scouts, count=FIT):
    plans = tuple(product(commands, repeat=layout.length))
    tapes = [chunks(events((baseline.trace(trial),), layout.idle), layout.length) for trial, _ in scouts]
    observed = [(value - trials.floor) / (1. - trials.floor) for _, value in scouts]
    for index in range(count):
        shared = Random(f'{seed}:{index}:ordered-program').choice(plans)

        def assignment(reading):
            return Random(f'{seed}:{index}:{reading}:ordered-program').choice(plans) if index % 2 else shared

        actor = Program(layout, assignment, idle, fallback)
        evidence = observe(trials, actor, 'ordered_program_fit')
        if evidence is None:
            return ()
        path, score = evidence
        tapes.append(chunks(events((path,), layout.idle), layout.length))
        observed.append(score)
    return predict(tapes, observed, plans, commands)


def screen_programs(trials, reference, productive, idle, seed, layout, scouts):
    reserve = 2 * SCREEN + baseline.CONFIRM
    usable = trials.available() - reserve
    if usable < 1:
        return None, dict(status='ordered_budget', length=layout.length)
    if len(productive) ** layout.length > MAX_PROGRAMS:
        return None, dict(status='ordered_program_space', length=layout.length)
    fitted = fitting(trials, productive, idle, reference.fallback, seed, layout, scouts, min(FIT, usable))
    if not fitted:
        return None, dict(status='ordered_fit_declined', length=layout.length)
    default, conditional = fitted
    candidates = (OfferedProgram(layout, default, (), idle, reference.fallback),
                  OfferedProgram(layout, default, conditional, idle, reference.fallback))
    scored = []
    for index, candidate in enumerate(candidates):
        screen = [observe(trials, candidate, 'ordered_program_screen') for _ in range(SCREEN)]
        if any(record is None for record in screen):
            return None, dict(status='ordered_screen_declined', length=layout.length)
        scored.append((mean(value for _, value in screen), -index))
    selected = -max(scored)[1]
    final = [observe(trials, candidates[selected], 'ordered_program_confirmation') for _ in range(baseline.CONFIRM)]
    if any(record is None for record in final):
        return None, dict(status='ordered_confirmation_declined', length=layout.length)
    gain = mean(value for _, value in final)
    details = dict(status='ordered_confirmed' if gain >= baseline.MIN_GAIN else 'ordered_gain_declined',
                   predicted_selection=selected, length=layout.length, confirmed=gain, fitting=min(FIT, usable))
    return (candidates[selected] if gain >= baseline.MIN_GAIN else None), details


def propose(trials, reference, commands, idle, seed):
    productive = tuple(command for command in commands if command not in (idle, reference.fallback))
    if len(productive) < 2 or trials.available() <= baseline.SCOUT + 2 * SCREEN + baseline.CONFIRM:
        return None, dict(status='ordered_budget')
    layout, scouts = readback(trials, productive, reference.fallback, seed)
    if layout is None:
        return None, dict(status='ordered_readback')
    return screen_programs(trials, reference, productive, idle, seed, layout, scouts)
