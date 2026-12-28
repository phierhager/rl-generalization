"""Identify numerical command readbacks on separate protected trajectory folds."""

from collections import Counter
from dataclasses import dataclass


def events(histories, idle):
    return tuple(tuple((word, command) for word, command in zip(words, commands, strict=True) if word != idle)
                 for words, commands in histories)


def modal_idle(histories):
    words = Counter(word for sequence, _ in histories for word in sequence)
    if not words or any(type(word) is not int for word in words):
        return None
    idle, count = words.most_common(1)[0]
    return idle if 2 * count > words.total() else None


def chunks(rows, length):
    if any(not row or len(row) % length for row in rows):
        return ()
    return tuple(row[i:i + length] for row in rows for i in range(0, len(row), length))


@dataclass(frozen=True)
class MaskReadback:
    idle: int
    stages: int
    offset: int
    bits: tuple

    def decode(self, reading):
        position, mask = divmod(reading - self.offset, 1 << len(self.bits))
        context, stage = divmod(position, self.stages)
        return context, stage, mask

    def agrees(self, histories):
        binding = dict(self.bits)
        blocks = chunks(events(histories, self.idle), self.stages)
        if not blocks:
            return False
        for block in blocks:
            expected_context, _, _ = self.decode(block[0][0])
            mask = 0
            for stage, (word, command) in enumerate(block):
                actual = self.decode(word)
                if actual != (expected_context, stage, mask) or command not in binding:
                    return False
                if mask.bit_count() == stage:
                    mask |= binding[command]
        return True


def fit_mask(histories, commands):
    idle = modal_idle(histories)
    if idle is None:
        return None
    rows = events(histories, idle)
    width = 1 << len(commands)
    options = []
    for length in range(2, len(commands) + 1):
        blocks = chunks(rows, length)
        if not blocks:
            continue
        offset = blocks[0][0][0] % (length * width)
        binding = {}
        for opening, following, *_ in blocks:
            bit = (following[0] - offset) % width
            binding.setdefault(opening[1], set()).add(bit)
        if set(binding) != set(commands) or any(len(values) != 1 for values in binding.values()):
            continue
        bits = tuple(sorted((command, next(iter(values))) for command, values in binding.items()))
        if {bit for _, bit in bits} != {1 << position for position in range(len(commands))}:
            continue
        model = MaskReadback(idle, length, offset, bits)
        if model.agrees(histories):
            options.append(model)
    return options[0] if len(options) == 1 else None


@dataclass(frozen=True)
class AffineReadback:
    idle: int
    scale: int
    responses: tuple

    def agrees(self, histories):
        bindings = dict(self.responses)
        blocks = chunks(events(histories, self.idle), 2)
        return bool(blocks) and all(bindings.get(command) == second - self.scale * first
                                    for (first, command), (second, _) in blocks)

    def alignment(self, current):
        if self.idle != current.idle or self.scale != current.scale:
            return None
        if {value for _, value in self.responses} != {value for _, value in current.responses}:
            return None
        reverse = {value: command for command, value in current.responses}
        return tuple((command, reverse[value]) for command, value in self.responses)


def fit_affine(histories, commands):
    idle = modal_idle(histories)
    if idle is None:
        return None
    blocks = chunks(events(histories, idle), 2)
    if not blocks:
        return None
    options = []
    for scale in range(2, 2 * len(commands) + 1):
        model = {}
        for (first, command), (second, _) in blocks:
            model.setdefault(command, set()).add(second - scale * first)
        if set(model) != set(commands) or any(len(responses) != 1 for responses in model.values()):
            continue
        responses = tuple(sorted((command, next(iter(values))) for command, values in model.items()))
        if len({value for _, value in responses}) == len(commands):
            options.append(AffineReadback(idle, scale, responses))
    return options[0] if len(options) == 1 else None


def checked_fit(histories, commands, fit):
    first, second = histories[::2], histories[1::2]
    model = fit(first, commands)
    if model is not None and model == fit(second, commands) and model.agrees(second):
        return model
    return None
