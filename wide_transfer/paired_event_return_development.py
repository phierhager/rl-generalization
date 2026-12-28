"""Compare additive and interacting returns after discovering two public decision events."""

from collections import Counter
from itertools import product
from random import Random
from statistics import mean
from unittest.mock import patch

import numpy as np

from wide_transfer import omission_localized_return_development as omission
from wide_transfer.scope_monitor_tasks import KEEP


FOCUSED, ADDITIVE, JOINT = ARMS = 'localized_terminal_fit', 'additive_pair_fit', 'joint_pair_fit'
NAMESPACE = 'disclosed-protected-pair-return'
LAMBDA, LIMIT = .10, 128
panel, model = omission.panel, omission.model


def paired_events(scout, retained):
    if retained is None or len(retained) != 2:
        return None
    observed = Counter(tuple(word for word in words[:len(actions)] if word in retained)
                       for words, actions, _ in scout)
    order, count = observed.most_common(1)[0]
    return order if count >= 5 and len(order) == 2 and set(order) == set(retained) else None


class PairLogger:
    guards, table = {}, {}

    def __init__(self, fallback, roles, pairs, count, seed):
        self.representation, self.fallback, self.roles = self, fallback, roles
        rng, allocated = Random(seed), []
        while len(allocated) < count:
            block = list(pairs)
            rng.shuffle(block)
            allocated.extend(block)
        self.assignments = iter(allocated[:count])

    def start(self, observation):
        return model.unwrap(observation), 0, next(self.assignments)

    def advance(self, context, _command, observation):
        reading, phase, commands = context
        if phase < len(self.roles) and reading == self.roles[phase]:
            phase += 1
        return model.unwrap(observation), phase, commands

    def action(self, context, _remaining, abort=False):
        reading, phase, commands = context
        if abort:
            return self.fallback
        return commands[phase] if phase < len(self.roles) and reading == self.roles[phase] else KEEP


def encode(counts):
    counts = np.sqrt(np.asarray(counts, dtype=float))
    return counts / max(1., np.linalg.norm(counts))


def onsets(words):
    return [word for index, word in enumerate(words) if index == 0 or words[index-1] != word]


def tuple_kernel(first, second, interacting):
    first_choice = first[:, 0, None] == second[None, :, 0]
    second_choice = first[:, 1, None] == second[None, :, 1]
    return 1. + first_choice + second_choice + (first_choice & second_choice if interacting else 0.)


class PairPolicy:
    guards, table = {}, {}

    def __init__(self, roles, words, choices, traces, modelled, weights, interacting, fallback):
        self.representation, self.fallback, self.roles = self, fallback, roles
        self.readings = {word: index for index, word in enumerate(words)}
        self.choices = tuple(map(tuple, choices.tolist()))
        self.traces, self.weights = traces, weights
        self.similarity = tuple_kernel(choices, modelled, interacting)
        self.zeros = (0,) * len(words)

    def add(self, block, reading):
        index = self.readings.get(reading)
        if index is None:
            return block
        return (*block[:index], block[index]+1, *block[index+1:])

    def choose(self, counts):
        similarities = (1. + self.traces @ encode(counts)) * self.weights
        values = self.similarity @ similarities
        return self.choices[int(values.argmax())]

    def start(self, observation):
        reading = model.unwrap(observation)
        return reading, 0, self.add(self.zeros, reading), ()

    def advance(self, context, command, observation):
        previous, phase, counts, chosen = context
        reading = model.unwrap(observation)
        if phase == 0:
            if previous == self.roles[0]:
                favored = self.choose(counts)
                if command == favored[0]:
                    chosen, phase = favored, 1
            elif reading != previous:
                counts = self.add(counts, reading)
        elif phase == 1 and previous == self.roles[1]:
            phase = 2
        return reading, phase, counts, chosen

    def action(self, context, _remaining, abort=False):
        reading, phase, counts, chosen = context
        if abort:
            return self.fallback
        if phase < len(self.roles) and reading == self.roles[phase]:
            return (self.choose(counts) if phase == 0 else chosen)[phase]
        return KEEP


def fit(data, roles, fallback):
    histories, decisions, payouts = [], [], []
    for observations, actions, value in data:
        readings = observations[:len(actions)]
        locations = [index for index, word in enumerate(readings) if word in roles]
        if len(locations) == 2 and tuple(readings[index] for index in locations) == roles:
            histories.append(onsets(readings[:locations[0]+1]))
            decisions.append(tuple(actions[index] for index in locations))
            payouts.append(value)
    if len(decisions) < len(data) * .80 or len(set(decisions)) < 4:
        return None
    counts = Counter(word for history in histories for word in history)
    words = tuple(word for word, _ in counts.most_common(LIMIT))
    prefixes = [Counter(history) for history in histories]
    matrix = np.asarray([encode([history[word] for word in words]) for history in prefixes])
    modelled = np.asarray(decisions)
    choices = np.asarray(sorted(set(decisions)))
    similarity = 1. + matrix @ matrix.T
    target = np.asarray(payouts) - mean(payouts)
    policies = {}
    for arm, interacting in ((ADDITIVE, False), (JOINT, True)):
        kernel = similarity * tuple_kernel(modelled, modelled, interacting) + LAMBDA * np.eye(len(matrix))
        weights = np.linalg.solve(kernel, target)
        policies[arm] = PairPolicy(roles, words, choices, matrix, modelled, weights, interacting, fallback)
    return policies, len(choices), len(decisions)


def evaluate(identity, namespace=NAMESPACE):
    family, law, draw = identity
    evidence = {}
    with patch.object(omission, 'NAMESPACE', namespace):
        rows = {row['arm']: row for row in omission.evaluate(identity, evidence=evidence)}
    outcome = rows[omission.LOCALIZED]
    base = dict(family=family, law=law, draw=draw, scope=False, paired=False, pair_options=0, supported_pairs=0,
                fitting_charge=outcome['fitting_charge'], gain=outcome['gain'],
                reference_gain=rows[omission.FULL]['gain'], assessment_charge=outcome['assessment_charge'])
    roles = paired_events(evidence['scout'], evidence['retained'])
    if roles is None:
        return [dict(base, arm=arm) for arm in ARMS]
    seed = f'{namespace}:{family}:{draw}'
    notice = []

    def logger(moves, fallback):
        notice.append(fallback)
        return PairLogger(fallback, roles, tuple(product(moves, repeat=2)), evidence['remaining'], seed)

    data, commands, charge, scope = model.feedback.gather(
        panel, family, law, f'{seed}:joint-fit', evidence['remaining'], logger)
    if scope or commands != evidence['commands'] or len(data) != evidence['remaining'] or len(notice) != 1:
        raise ValueError('both pair models require the same complete protected factorial log')
    models = fit(data, roles, notice[0])
    result = [dict(base, arm=FOCUSED)]
    if models is None:
        return [dict(base, arm=arm, attempted_pair=arm != FOCUSED) for arm in ARMS]
    policies, options, support = models
    for arm in (ADDITIVE, JOINT):
        tested, _, spent, scope = model.feedback.gather(panel, family, law, f'{seed}:assessment', model.ASSESS,
                                                        lambda _, _fallback: policies[arm])
        result.append(dict(base, arm=arm, scope=scope, paired=True, pair_options=options, supported_pairs=support,
                           fitting_charge=evidence['charged']+charge, assessment_charge=spent,
                           gain=mean(value for _, _, value in tested) if len(tested) == model.ASSESS else None))
    return result
