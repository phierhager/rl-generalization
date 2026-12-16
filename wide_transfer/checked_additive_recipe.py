"""Propose repeated finite plans from a checked additive public readout."""

from collections import Counter, defaultdict
from dataclasses import asdict, dataclass
from itertools import combinations, permutations

from wide_transfer.history_return_contrast_development import unwrap


@dataclass(frozen=True)
class Chart:
    idle: int
    period: int
    modulus: int | None
    neutral: int
    effects: tuple
    counts: tuple
    consuming = True

    def delta(self, before, after):
        difference = after - before
        return difference if self.modulus is None else difference % self.modulus


def deltas(episodes, period, *, interior):
    by_action = defaultdict(list)
    for path in episodes:
        for index, ((before, command), (after, _)) in enumerate(zip(path[:-1], path[1:], strict=True)):
            if (index % period != period - 1) == interior:
                by_action[command].append(after - before)
    return by_action


def modulus_options(rows, lower):
    supported = set()
    for changes in rows.values():
        popular = [value for value, _ in Counter(changes).most_common(4)]
        supported.update(abs(a - b) for a, b in combinations(popular, 2) if abs(a - b) > lower)
    return None, *sorted(supported)


def transition_models(episodes, commands, period):
    train, held = episodes[::2], episodes[1::2]
    fitting, checking = (deltas(split, period, interior=True) for split in (train, held))
    if any(min(len(fitting[a]), len(checking[a])) < 6 for a in commands):
        return
    limits = [word for path in train for word, _ in path]
    for modulus in modulus_options(fitting, max(limits) - min(limits)):
        def translate(value):
            return value if modulus is None else value % modulus

        effects = {action: Counter(map(translate, fitting[action])).most_common(1)[0][0] for action in commands}
        if len(set(effects.values())) != len(commands):
            continue
        if any(sum(translate(value) == effects[action] for value in split[action]) < 0.95 * len(split[action])
               for split in (fitting, checking) for action in commands):
            continue
        boundaries = [deltas(split, period, interior=False) for split in (train, held)]
        if any(sum(translate(value) == effects[action] for action, values in split.items() for value in values)
               > 0.25 * sum(map(len, split.values())) for split in boundaries):
            continue
        yield modulus, tuple(sorted(effects.items()))


def decode_recipe(episodes, period, modulus):
    train, held = ({word for path in episodes[fold::2] for word, _ in path[::period]} for fold in range(2))
    if min(len(train), len(held)) < 6:
        return set()
    anchor, other = sorted(train)[:2]
    counts = tuple((a, b, period - a - b) for a in range(period + 1) for b in range(period + 1 - a))
    allowed = set()
    for radix in range(period + 1, 65):
        offsets = tuple(a * radix + b for a, b, _ in counts)
        for first in offsets:
            for second in offsets:
                difference = second - first
                if difference == 0:
                    continue
                if modulus is None:
                    step, remainder = divmod(other - anchor, difference)
                    if remainder:
                        continue
                    words = tuple(anchor + (offset - first) * step for offset in offsets)
                else:
                    try:
                        step = (other - anchor) * pow(difference, -1, modulus) % modulus
                    except ValueError:
                        continue
                    words = tuple((anchor + (offset - first) * step) % modulus for offset in offsets)
                if len(set(words)) == len(words) and train.issubset(words) and held.issubset(words):
                    allowed.add(tuple(sorted(zip(words, counts, strict=True))))
    return allowed


def infer(histories, commands):
    """Find one chart from two folds of authenticated observation-command traces."""
    if len(histories) < 6 or len(set(commands)) != 4:
        return None
    if any(type(word) is not int or command not in commands for path in histories for word, command in path):
        return None
    training = Counter(word for path in histories[::2] for word, _ in path)
    if not training:
        return None
    idle = training.most_common(1)[0][0]
    events = tuple(tuple((word, action) for word, action in path if word != idle) for path in histories)
    possible = set()
    for period in range(2, 9):
        if any(len(path) < 2 * period or len(path) % period for path in events):
            continue
        for modulus, effects in transition_models(events, commands, period):
            neutral = next((action for action, effect in effects if effect == 0), None)
            if neutral is not None:
                possible.update(Chart(idle, period, modulus, neutral, effects, counts)
                                for counts in decode_recipe(events, period, modulus))
    return next(iter(possible)) if len(possible) == 1 else None


@dataclass(frozen=True)
class InProgress:
    position: int
    plan: tuple
    last_reading: int | None
    last_command: int | None
    at_event: bool


class RecipePolicy:
    guards, table = {}, {}

    def __init__(self, chart, commands, fallback):
        self.chart, self.fallback, self.representation = chart, fallback, self
        self.effects, self.counts, self.commands = dict(chart.effects), dict(chart.counts), commands

    def start(self, observation):
        return self.advance(InProgress(0, (), None, None, False), self.fallback, observation)

    def advance(self, state, command, observation):
        if state is None:
            return None
        observed = unwrap(observation)
        last_command = command if state.at_event else state.last_command
        if observed == self.chart.idle:
            return InProgress(state.position, state.plan, state.last_reading, last_command, False)
        plan = state.plan
        if state.position == 0:
            counts = self.counts.get(observed)
            if counts is None:
                return None
            plan = tuple(action for action, count in zip(self.commands, counts, strict=True) for _ in range(count))
        elif (type(observed) is not int or self.effects.get(last_command) != self.chart.delta(state.last_reading, observed)):
            return None
        return InProgress((state.position + 1) % self.chart.period, plan, observed, last_command, True)

    def action(self, state, _remaining, abort=False):
        if abort or state is None:
            return self.fallback
        return state.plan[state.position - 1] if state.at_event else self.chart.neutral

    def contradiction(self, state, command, result):
        return not result.done and state is not None and self.advance(state, command, result.observation) is None

    def record(self):
        return dict(chart=asdict(self.chart), commands=self.commands, fallback=self.fallback)


def programs(chart, commands, reference):
    """Leave the correspondence between recipe counts and command names to outcome checks."""
    return tuple(RecipePolicy(chart, choice, reference) for choice in permutations(sorted(set(commands) - {chart.neutral})))
