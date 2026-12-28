"""Infer repeated inventory and resource counters from unwrapped integer reading histories."""

from collections import Counter
from dataclasses import dataclass
from itertools import product
from math import gcd

import numpy as np


@dataclass(frozen=True)
class Reading:
    context: int
    phase: int
    stock: tuple[int, ...]
    budget: int


@dataclass(frozen=True)
class Layout:
    idle: int
    unit: int
    radix: int
    axes: int
    budget: int
    phases: int

    def decode(self, word):
        if type(word) is not int or word == self.idle:
            return None
        code, extra = divmod(word - self.idle, self.unit)
        if code < 1 or extra:
            return None
        body, quantity = divmod(code-1, self.radix**self.axes)
        profile, phase = divmod(body // (1+self.budget), self.phases)
        stock = []
        for _ in range(self.axes):
            quantity, digit = divmod(quantity, self.radix)
            stock.append(digit)
        return Reading(profile, phase, tuple(reversed(stock)), body % (1+self.budget))

    def encode(self, reading):
        body = (reading.context*self.phases + reading.phase)*(self.budget+1) + reading.budget
        for level in reading.stock:
            body = self.radix*body + level
        return self.idle + self.unit*(1+body)


def compact(episodes):
    counts = Counter(word for words, actions, _ in episodes for word in words[:-1])
    if not counts or any(type(word) is not int for word in counts):
        return None
    idle, frequency = counts.most_common(1)[0]
    if not .5 <= frequency / counts.total() <= .95 or idle != min(counts):
        return None
    unit = gcd(*(word-idle for word in counts))
    return idle, unit


def traces(episodes, idle, unit, keep):
    for words, commands, _ in episodes:
        yield np.array([((word-idle)//unit-1, command == keep)
                        for word, command in zip(words[:-1], commands, strict=True) if word != idle])


def split_coordinates(traces):
    words = np.concatenate([trial[:, 0] for trial in traces])
    held = np.concatenate([trial[:, 1] for trial in traces]).astype(bool)
    age = np.concatenate([np.arange(len(trial)) for trial in traces])
    return words, held, age


def chart_checks(layout, words, anchor, clock):
    size = layout.radix**layout.axes
    body, payload = np.divmod(words, size)
    progression, budget = np.divmod(body, layout.budget+1)
    profile, phase = np.divmod(progression, layout.phases)
    if not np.array_equal(clock % layout.phases, phase):
        return False
    initial = phase == 0
    if any(payload[initial]) or np.any(budget[initial] != layout.budget):
        return False
    interior = ~initial[1:]
    if np.any(profile[1:][interior] != profile[:-1][interior]):
        return False
    if np.any(budget[1:][interior] > budget[:-1][interior]):
        return False
    no_op = interior & anchor[:-1]
    if np.any(budget[1:][no_op] != budget[:-1][no_op]) or np.any(payload[1:][no_op] != payload[:-1][no_op]):
        return False
    for _ in range(layout.axes):
        payload, digit = np.divmod(payload, layout.radix)
        if np.any(digit[1:][interior] < digit[:-1][interior]):
            return False
    return True


def layouts(first, second, keep):
    """Compare integer layouts that preserve reset, stage, stock, and idle directions."""
    if not first or not second:
        return ()
    packed = compact(first)
    if packed is None:
        return ()
    idle, unit = packed
    split = []
    for episodes in (first, second):
        if any(word < idle or (word-idle) % unit for words, _, _ in episodes for word in words):
            return ()
        records = tuple(traces(episodes, idle, unit, keep))
        if any(len(trial) < 4 for trial in records):
            return ()
        lengths = [len(trial) for trial in records]
        counts = set(k for k in range(2, 11) if all(n % k == 0 for n in lengths))
        split.append((counts, split_coordinates(records)))
    fitted = []
    for radix, axes, budget, phases in product(range(2, 7), range(1, 5), range(1, 9), sorted(split[0][0] & split[1][0])):
        chart = Layout(idle, unit, radix, axes, budget, phases)
        if all(chart_checks(chart, *records) for _, records in split):
            fitted.append(chart)
    return tuple(fitted)
