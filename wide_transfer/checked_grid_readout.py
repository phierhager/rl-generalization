"""Discover an ordered-grid reading layout and check it on separate reset histories."""

from collections import defaultdict
from dataclasses import dataclass
from math import gcd

from wide_transfer import checked_grid_effects as effects


@dataclass(frozen=True)
class GridReadout:
    origin: int
    unit: int
    size: int
    contexts: int

    @property
    def width(self):
        return self.size ** 2 + 2 * self.size - 1

    def decode(self, word):
        if type(word) is not int:
            return None
        code, remainder = divmod(word - self.origin, self.unit)
        context, payload = divmod(code, self.width)
        if remainder or not 0 <= context < self.contexts:
            return None
        coordinate = divmod(payload, self.size) if payload < self.size ** 2 else None
        total = sum(coordinate) if coordinate is not None else payload - self.size ** 2
        return effects.Reading(context, coordinate, total)


def candidates(episodes):
    all_words = [word for words, _ in episodes for word in words]
    if any(type(word) is not int for word in all_words):
        return
    words = sorted(set(all_words))
    if len(words) < 2:
        return
    unit = gcd(*(right - left for left, right in zip(words[:-1], words[1:], strict=True)))
    initial = {history[0] for history, _ in episodes}
    span = (words[-1] - words[0]) // unit
    for size in range(3, 13):
        width = size ** 2 + 2 * size - 1
        for first, step in ((words[0], unit), (words[-1], -unit)):
            for padding in range(width):
                groups = (span + padding) // width + 1
                if not 2 <= groups <= 12:
                    continue
                chart = GridReadout(first - padding * step, step, size, groups)
                layout = {word: chart.decode(word) for word in words}
                if any(layout[word].coordinate is None for word in initial):
                    continue
                revealed = sum(layout[word].coordinate is not None for word in all_words)
                if .12 * len(all_words) <= revealed <= .75 * len(all_words):
                    yield chart, layout


def fitted_models(episodes):
    adjacent = {(before, command, after) for words, commands in episodes
                for (before, after), command in zip(zip(words[:-1], words[1:], strict=True), commands, strict=True)}
    for chart, layout in candidates(episodes):
        edges = defaultdict(set)
        for before, command, after in adjacent:
            left, right = layout[before], layout[after]
            if left.coordinate is not None and right.coordinate is not None:
                edges[left.context, command].add((left.coordinate, right.coordinate))
        try:
            model = effects.BoundedEffects(chart.size, edges)
        except ValueError:
            continue
        yield chart, model


def confidence_checks(chart, model, episodes):
    forecasts = observed = 0
    for words, commands in episodes:
        readings = tuple(map(chart.decode, words))
        if None in readings:
            return None
        for time, note in enumerate(effects.replay(readings, commands, model)):
            if note.contradicted:
                return None
            if time and note.reading.coordinate is not None:
                observed += 1
                forecasts += note.prior_states == {note.reading.coordinate}
    return forecasts, observed


def identify(episodes):
    """Select a unique layout by independent predicted-response compatibility."""
    split = len(episodes) // 2
    validated = []
    for chart, model in fitted_models(episodes[:split]):
        checks = confidence_checks(chart, model, episodes[split:])
        if checks is None or not checks[0]:
            continue
        readouts = [(tuple(map(chart.decode, words)), commands) for words, commands in episodes]
        try:
            refitted = effects.BoundedEffects(chart.size, effects.revealed_edges(readouts))
        except ValueError:
            continue
        if confidence_checks(chart, refitted, episodes) is None:
            continue
        if validated:
            return None
        validated.append((chart, refitted, checks))
    return validated[0] if validated else None
