"""Fit and check set-valued updates on a partially revealed, bounded grid."""

from collections import defaultdict
from dataclasses import dataclass
from functools import lru_cache
from itertools import product

import numpy as np


@dataclass(frozen=True)
class Reading:
    context: int
    coordinate: tuple[int, int] | None
    total: int


def revealed_edges(episodes):
    data = defaultdict(set)
    for readings, commands in episodes:
        for (before, after), action in zip(zip(readings[:-1], readings[1:], strict=True), commands, strict=True):
            if before.coordinate is not None and after.coordinate is not None:
                data[before.context, action].add((before.coordinate, after.coordinate))
    return data


@lru_cache(maxsize=16)
def clipped_translations(size):
    axis = np.arange(size)
    values = {tuple(np.clip(axis + offset, lower, upper))
              for offset, lower in product(range(1 - size, size), range(size)) for upper in range(lower, size)}
    result = np.array(sorted(values))
    result.setflags(write=False)
    return result


class RecordedEffects:
    """Keep observed transitions and every next state for an unobserved transition."""

    def __init__(self, size, edges):
        by_state = defaultdict(set)
        for (context, command), examples in edges.items():
            for start, end in examples:
                by_state[context, command, start].add(end)
        self.known = {key: frozenset(values) for key, values in by_state.items()}
        self.grid = frozenset(product(range(size), repeat=2))

    def outcomes(self, context, command, coordinate):
        return self.known.get((context, command, coordinate), self.grid)


class BoundedEffects:
    """Retain every coordinate permutation and clipped translation compatible with the log."""

    def __init__(self, size, edges):
        maps = clipped_translations(size)
        self.maps = maps
        self.options = {}
        self.grid = frozenset(product(range(size), repeat=2))
        for key, records in edges.items():
            before, after = (np.array(part) for part in zip(*sorted(records), strict=True))
            orientations = []
            for order in ((0, 1), (1, 0)):
                possible = tuple(np.flatnonzero(np.all(maps[:, before[:, axis]] == after[:, index], axis=1))
                                 for index, axis in enumerate(order))
                if all(len(choices) for choices in possible):
                    orientations.append((order, possible))
            if not orientations:
                raise ValueError(f'the bounded update class contradicts recorded outcomes for {key}')
            self.options[key] = orientations

    @lru_cache(maxsize=16_384)
    def outcomes(self, context, command, coordinate):
        choices = self.options.get((context, command))
        if choices is None:
            return self.grid
        destinations = set()
        for order, maps in choices:
            left, right = (np.unique(self.maps[rows, coordinate[axis]]) for rows, axis in zip(maps, order, strict=True))
            destinations.update(product(left, right))
        return frozenset(destinations)


@dataclass(frozen=True)
class Evidence:
    reading: Reading
    states: frozenset
    prior_states: frozenset
    contradicted: bool


def compatible_states(model, states, reading):
    if reading.coordinate is not None:
        return states & {reading.coordinate}
    return frozenset(state for state in states if sum(state) == reading.total)


def successor_states(model, reading, action, states):
    return frozenset().union(*(model.outcomes(reading.context, action, state) for state in states))


def replay(readings, commands, model):
    """Propagate feasible states and latch after an emission excludes all forecasts."""
    states = model.grid
    contradicted = False
    for index, reading in enumerate(readings):
        if index:
            states = successor_states(model, readings[index - 1], commands[index - 1], states)
        compatible = compatible_states(model, states, reading)
        contradicted = contradicted or not compatible
        yield Evidence(reading, compatible, states, contradicted)
        if contradicted:
            break
        states = compatible
