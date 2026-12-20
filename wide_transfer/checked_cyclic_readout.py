"""Discover and check a finite public state with action-dependent cyclic updates."""

from collections import Counter, defaultdict
from dataclasses import dataclass
from functools import cached_property
from itertools import combinations
from math import gcd


MIN_TOKENS, MAX_TOKENS = 12, 192
MIN_GAP, MIN_COVERAGE = 2.5, .98
MIN_EPISODES, MIN_ACTION_GAIN = 3, .10


def inventory(episodes):
    return Counter(word for observations, pressed, _ in episodes for word in observations[:len(pressed)])


def common_words(counts):
    ranked = counts.most_common()
    total, covered = sum(counts.values()), 0
    cuts = []
    for index, (_, count) in enumerate(ranked[:-1], 1):
        covered += count
        if MIN_TOKENS <= index <= MAX_TOKENS and .2 <= covered / total <= .9:
            cuts.append((count / ranked[index][1], index))
    if not cuts:
        return ()
    gap, size = max(cuts)
    return tuple(sorted(word for word, _ in ranked[:size])) if gap >= MIN_GAP else ()


def tracks(tokens, maximum):
    """Find short recurring code tracks and candidate wrap points from observed gaps."""
    gaps = Counter(right - left for left, right in combinations(tokens, 2))
    count, minimum = len(tokens), maximum + 1
    for step, votes in gaps.most_common(12):
        if votes < count / 3:
            break
        if all((word - tokens[0]) % step == 0 for word in tokens):
            span = (tokens[-1] - tokens[0]) // step
            if count - 1 <= span <= 3 * count // 2:
                for stride, origin in ((step, tokens[0]), (-step, tokens[-1])):
                    positions = frozenset((word - origin) // stride for word in tokens)
                    yield stride, None, origin, positions
        moduli = {minimum}
        for gap in gaps:
            for signed in (gap, -gap):
                residue = (signed - minimum) % step
                if residue <= min(step // 2, 2048):
                    moduli.add(minimum + residue)
        for modulus in sorted(moduli):
            if gcd(step, modulus) != 1:
                continue
            for stride in (step, -step):
                inverse = pow(stride, -1, modulus)
                indices = sorted(word * inverse % modulus for word in tokens)
                gap, start = max(((next_ - previous) % modulus, index) for index, (previous, next_) in
                                 enumerate(zip(indices[-1:] + indices[:-1], indices, strict=True)))
                if count - 1 <= modulus - gap <= 3 * count // 2:
                    origin = stride * indices[start] % modulus
                    positions = frozenset((word - origin) * inverse % modulus for word in tokens)
                    yield stride, modulus, origin, positions


def repeated_layout(positions):
    span = max(positions) + 1
    for width in range(2, min(17, span // 3 + 1)):
        if span % width:
            continue
        mask = frozenset(position % width for position in positions)
        groups = span // width
        if len(mask) * groups == len(positions):
            return width, groups, mask
    return None


@dataclass(frozen=True)
class Readout:
    modulus: int | None
    origin: int
    step: int
    alphabet: int
    censored: int
    width: int
    groups: int
    cues: frozenset

    @property
    def size(self):
        return self.alphabet - 1

    @cached_property
    def inverse(self):
        return pow(self.step, -1, self.modulus)

    def decode(self, observation):
        if type(observation) is not int or observation < 0:
            return None
        difference = observation - self.origin
        if self.modulus is None:
            coordinate, remainder = divmod(difference, self.step)
            if remainder:
                return None
        else:
            if observation >= self.modulus:
                return None
            coordinate = difference * self.inverse % self.modulus
            if coordinate > self.modulus // 2:
                coordinate -= self.modulus
        block, symbol = divmod(coordinate + self.censored, self.alphabet)
        group, cue = divmod(block, self.width)
        if not 0 <= group < self.groups or cue not in self.cues:
            return None
        state = None if symbol == self.censored else symbol - (symbol > self.censored)
        return group, cue, state


def readouts(counts):
    if not counts or any(type(word) is not int or word < 0 for word in counts):
        return ()
    common = common_words(counts)
    if not common:
        return ()
    total = sum(counts.values())
    candidates = set()
    for stride, modulus, origin, positions in tracks(common, max(counts)):
        layout = repeated_layout(positions)
        if layout is None:
            continue
        for width in range(3, min(65, abs(stride) + 1)):
            if stride % width or (modulus is not None and gcd(stride // width, modulus) != 1):
                continue
            for offset in (0, width - 1):
                readout = Readout(modulus, origin, stride // width, width, offset, *layout)
                decoded = [(readout.decode(word), count) for word, count in counts.items()]
                valid = [(value, count) for value, count in decoded if value is not None]
                visible = {value[2] for value, _ in valid if value[2] is not None}
                if sum(count for _, count in valid) >= MIN_COVERAGE * total and len(visible) == readout.size:
                    candidates.add(readout)
    return tuple(sorted(candidates, key=lambda readout: (readout.alphabet, readout.modulus or 0,
                                                         readout.origin, readout.step, readout.censored)))


def revealed_changes(episodes, readout):
    evidence, null = defaultdict(Counter), defaultdict(Counter)
    witnesses = defaultdict(set)
    for reset, (words, pressed, _) in enumerate(episodes):
        items = [readout.decode(word) for word in words]
        for previous, command, current in zip(items[:-1], pressed, items[1:], strict=True):
            if previous is None or current is None or previous[2] is None or current[2] is None:
                continue
            cue = previous[1]
            delta = (current[2] - previous[2]) % readout.size
            evidence[cue, command][delta] += 1
            null[cue][delta] += 1
            witnesses[cue, command].add(reset)
    return evidence, witnesses, null


def updates(episodes, readout, commands):
    evidence, witnesses, null = revealed_changes(episodes, readout)
    required = {(cue, command) for cue in readout.cues for command in commands}
    if any(len(witnesses[key]) < MIN_EPISODES or len(evidence[key]) != 1 for key in required):
        return None
    fitted = {key: next(iter(evidence[key])) for key in required}
    return fitted, {(cue, command): null[cue].most_common(1)[0][0] for cue, command in required}


def path(episode, readout, changes):
    words, pressed, _ = episode
    state, last_cue = None, None
    for index, word in enumerate(words):
        current = readout.decode(word)
        if current is None:
            state, last_cue = None, None
            yield None, None, None, None
            continue
        group, cue, revealed = current
        if index and state is not None:
            delta = changes.get((last_cue, pressed[index - 1]))
            state = (state + delta) % readout.size if delta is not None else None
        prediction = state
        state = revealed if revealed is not None else state
        last_cue = cue
        yield group, cue, revealed, prediction


def prediction_counts(episodes, readout, changes):
    matches, predicted, eligible = 0, 0, 0
    for episode in episodes:
        for _, _, pulse, forecast in tuple(path(episode, readout, changes))[1:]:
            if pulse is not None:
                eligible += 1
                predicted += forecast is not None
                matches += forecast == pulse
    return matches, predicted, eligible


def direction_signatures(episodes, readout, changes, commands):
    """Compare decision directions across valid readouts up to relabeling."""
    labels, signatures = {}, []
    for episode in episodes:
        for goal, cue, pulse, prediction in path(episode, readout, changes):
            state = pulse if pulse is not None else prediction
            for command in commands:
                if state is None or (cue, command) not in changes:
                    signatures.append(None)
                else:
                    direction = (state + changes[cue, command] - goal) % readout.size
                    signatures.append(labels.setdefault(direction, len(labels)))
    return signatures


@dataclass(frozen=True)
class CheckedReadout:
    readout: Readout
    changes: dict
    checks: tuple
    action_blind_checks: tuple
    equivalent_models: int


def identify(episodes, commands):
    """Retain a readout only when separate histories agree on its decision directions."""
    split = len(episodes) // 2
    first, second = episodes[:split], episodes[split:]
    candidates = []
    for readout in readouts(inventory(first)):
        if readout.groups != readout.size:
            continue
        fit, repeat = updates(first, readout, commands), updates(second, readout, commands)
        if fit is None or repeat is None or fit[0] != repeat[0]:
            continue
        checks = prediction_counts(second, readout, fit[0])
        baseline = prediction_counts(second, readout, fit[1])
        matches, predicted, available = checks
        if (available and predicted == matches and predicted >= MIN_COVERAGE * available
                and baseline[1] == predicted and matches - baseline[0] >= MIN_ACTION_GAIN * available):
            signature = direction_signatures(episodes, readout, fit[0], commands)
            if candidates and signature != candidates[0][-1]:
                return None
            candidates.append((readout, fit[0], checks, baseline, signature))
    if not candidates:
        return None
    readout, changes, checks, blind, _ = candidates[0]
    return CheckedReadout(readout, changes, checks, blind, len(candidates))
