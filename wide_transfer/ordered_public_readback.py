"""Learn ordered action readbacks from matched differences in public readings."""

from collections import defaultdict
from dataclasses import dataclass
from functools import reduce
from math import gcd

from wide_transfer.sparse_command_readback import chunks, events, modal_idle


@dataclass(frozen=True)
class OrderedReadback:
    idle: int
    length: int
    modulus: int
    differences: tuple

    def reduce(self, difference):
        return difference % self.modulus if self.modulus else difference

    def accepts(self, stage, before, command, after):
        return dict(self.differences[stage]).get(command) == self.reduce(after - before)

    def agrees(self, histories):
        blocks = chunks(events(histories, self.idle), self.length)
        return bool(blocks) and all(self.accepts(stage, before, command, after)
                                    for block in blocks
                                    for stage, ((before, command), (after, _)) in enumerate(zip(block, block[1:])))


def fit_length(rows, commands, idle, length, reading_range, *, complete):
    records = [defaultdict(set) for _ in range(length - 1)]
    for block in chunks(rows, length):
        for stage, ((before, command), (after, _)) in enumerate(zip(block, block[1:])):
            records[stage][command].add(after - before)
    allowed = set(commands)
    if any(not set(stage) <= allowed or (complete and set(stage) != allowed) for stage in records):
        return None

    modulus = 0
    for stage in records:
        for differences in stage.values():
            first = min(differences)
            modulus = gcd(modulus, *(value - first for value in differences))
    if modulus and modulus < reading_range:
        return None

    def reduce_difference(values):
        value = min(values)
        return value % modulus if modulus else value

    differences = tuple(tuple(sorted((command, reduce_difference(values)) for command, values in stage.items()))
                        for stage in records)
    if any(len({difference for _, difference in stage}) != len(commands) for stage in differences):
        return None
    return OrderedReadback(idle, length, modulus, differences)


def compatible_layouts(histories, commands, *, complete):
    idle = modal_idle(histories)
    if idle is None:
        return []
    rows = events(histories, idle)
    if any(not row for row in rows):
        return []
    common_length = reduce(gcd, map(len, rows))
    values = [word for row in rows for word, _ in row]
    reading_range = max(max(values), idle) - min(min(values), idle) + 1
    candidates = []
    for length in range(2, common_length + 1):
        if common_length % length:
            continue
        model = fit_length(rows, commands, idle, length, reading_range, complete=complete)
        if model is not None and model.agrees(histories):
            candidates.append(model)
    return candidates


def fit(histories, commands):
    candidates = compatible_layouts(histories, commands, complete=True)
    return candidates[0] if len(candidates) == 1 else None
