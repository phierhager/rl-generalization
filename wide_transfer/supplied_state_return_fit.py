"""Positive controls that supply public state coordinates to the return fit."""

from unittest.mock import patch

import numpy as np

from wide_transfer import action_history_return_fit as fit
from wide_transfer import live_local_scope_transfer_external_tasks as local
from wide_transfer import live_replicated_scope_transfer_external_tasks as external
from wide_transfer import local_scope_replicated_reading_support as expanded
from wide_transfer.scope_monitor_tasks import KEEP


def phase_coordinates(task, reading, memory):
    phase, tick = memory
    goal = reading // (task.size + 1) // 5
    return np.eye(task.size)[(phase + tick - goal) % task.size]


def packet_coordinates(task, reading, mode):
    fields = []
    width = task.maximum_age + 1
    for _ in task.reliabilities:
        reading, age = divmod(reading, width)
        fields.append(age)
    ages = np.eye(width)[fields[::-1]].ravel()
    return np.outer(np.eye(task.modes)[mode], ages).ravel() / np.sqrt(len(fields))


def elastic_coordinates(task, reading, _memory):
    p, v, h = task.bins
    reading, heat = divmod(reading, h)
    reading, velocity = divmod(reading, v)
    reading, position = divmod(reading, p)
    target, side = divmod(reading, 2)
    point = 2. * position / (p - 1) - 1.
    fields = np.array([point, point - task.targets[target], 2. * velocity / (v - 1) - 1.,
                       2. * heat / (h - 1) - 1., 2. * side - 1.])
    products = np.outer(fields, fields)[np.triu_indices(len(fields))]
    return np.concatenate((fields, products)) / np.sqrt(len(fields))


COORDINATES = {external.PhaseUnwrapping: phase_coordinates, local.PacketAgeControl: packet_coordinates,
               external.Snapthrough: elastic_coordinates}


class SuppliedFeatures:
    def __init__(self, public, commands, task, law):
        self.public, self.labels, self.unknown = public, public.labels, public.unknown
        self.indices = {command: index for index, command in enumerate(commands)}
        self.task, self.law = task, law
        self.coordinates = COORDINATES[task]
        self.remember = getattr(task, 'remember', None)

    def word(self, observation):
        reading = self.task.decode_observation(observation) if self.law == 'observation' else observation
        return self.public.word(observation), reading

    def start(self, word):
        # The inherited terminal fit uses word zero to allocate its design matrix.
        encoded, reading = word if isinstance(word, tuple) else (word, 0)
        memory = self.remember(reading, None, KEEP, self.law) if self.remember else None
        return encoded, tuple(map(tuple, self.public.zero)), reading, memory

    def advance(self, state, command, word):
        previous, traces, _, memory = state
        encoded, reading = word
        updated = self.public.update(traces, previous)
        memory = self.remember(reading, memory, command, self.law) if self.remember else None
        return encoded, tuple(map(tuple, updated)), reading, memory

    def features(self, state):
        word, traces, reading, memory = state
        observed = self.public.features(word, traces, fit.model.HISTORY)
        return np.concatenate((observed, self.coordinates(self.task, reading, memory)))


def capacity(data, commands, task, law, horizon, vocabulary, *, labels):
    with patch.object(fit.model, 'LIMIT', vocabulary):
        retained = fit.model.public_features(data).labels
    additional = sorted(expanded.recurring_words(data).difference(retained))
    first = len(retained)
    retained.update({word: first + index for index, word in enumerate(additional)})
    features = SuppliedFeatures(fit.model.PublicFeatures(retained), commands, task, law)
    weights = (fit.teacher_weights(data, features, task, law, horizon) if labels
               else fit.terminal_weights(data, features, horizon))
    return features, weights


def engineering():
    phase = external.PhaseUnwrapping
    first = (2 * 5 + 3) * (phase.size + 1) + 4
    next_hidden = (2 * 5 + 4) * (phase.size + 1) + phase.sentinel
    raw = tuple((phase.scale * word + phase.offset) % phase.modulus for word in (first, next_hidden))
    public = fit.model.PublicFeatures({word: index for index, word in enumerate(raw)})
    commands = (*external.COMMANDS, KEEP)
    features = SuppliedFeatures(public, commands, phase, 'observation')
    starting = features.start(features.word(raw[0]))
    first_vector = features.features(starting)
    endings = [features.advance(starting, command, features.word(raw[1])) for command in external.COMMANDS]
    expected = [phase.advance(4, 1, command, 'observation') for command in external.COMMANDS]
    coordinates = [int(np.argmax(features.features(state)[-phase.size:])) for state in endings]
    if coordinates != expected or int(np.argmax(first_vector[-phase.size:])) != (4 + 1 - 2) % phase.size:
        raise ValueError('public phase memory must apply only executed commands and observed ticks')
