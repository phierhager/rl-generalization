"""Estimate public role relations from authenticated action assignments."""

from collections import Counter, defaultdict
from itertools import combinations
from statistics import mean


def responses(histories, model):
    start, stop, _, roles = model
    role_index = {word: index for index, group in enumerate(roles) for word in group}
    counts = defaultdict(Counter)
    for path, actions in histories:
        previous = {}
        for reading, action in zip(path[start:stop], actions[start:stop], strict=True):
            target = role_index.get(reading)
            if target is None:
                return {}
            for source, earlier in previous.items():
                counts[target, source, earlier][reading] += 1
            previous[target] = action
    return counts


def variation(first, second):
    left, right = first.total(), second.total()
    if min(left, right) < 20:
        return 0.
    return .5 * sum(abs(first[word] / left - second[word] / right) for word in first.keys() | second.keys())


def ranked_sources(data, roles, pair):
    return [sorted((
        (variation(data[target, source, pair[0]], data[target, source, pair[1]]), source)
        for source in range(len(roles)) if source != target
    ), reverse=True) for target in range(len(roles))]


def learn_links(model, histories, commands):
    first, second = (responses(histories[fold::2], model) for fold in (0, 1))
    roles = model[-1]
    if not first or not second or len(roles) < 3 or len(commands) < 2:
        return (), ()
    alternatives = [(ranked_sources(first, roles, pair), pair) for pair in combinations(commands, 2)]
    train, pair = max(alternatives, key=lambda item: mean(row[0][0] for row in item[0]))
    held = ranked_sources(second, roles, pair)
    links = []
    for discovery, confirmation in zip(train, held, strict=True):
        strongest, other = discovery[:2]
        repeated, competitor = confirmation[:2]
        if max(strongest[0], repeated[0]) < .26:
            links.append(None)
        elif (strongest[1] == repeated[1] and min(strongest[0], repeated[0]) >= .26
              and min(strongest[0] - other[0], repeated[0] - competitor[0]) >= .08):
            links.append(strongest[1])
        else:
            links.append(-1)
    return tuple(links), pair


def ordered_path(links):
    """Return an ordered chain when all links and the endpoint are resolved."""
    if not links or links.count(None) != 1 or -1 in links:
        return ()
    roots = set(range(len(links))) - {entry for entry in links if entry is not None}
    if len(roots) != 1:
        return ()
    path, index = [], next(iter(roots))
    while index is not None and index not in path:
        path.append(index)
        index = links[index]
    return tuple(path) if index is None and len(path) == len(links) else ()


def early_pairs(histories, boundary, roles):
    slots = []
    for time, column in enumerate(zip(*(path[:boundary] for path, _ in histories), strict=True)):
        train, held = (tuple(sorted(set(column[fold::2]))) for fold in (0, 1))
        if len(train) == 2 and train == held:
            slots.append((time, train))
    return tuple(slots) if len(slots) == len(roles) else ()


def observation_charts(roles, links, first, second, commands):
    charts = {}
    for target, group in enumerate(roles):
        for source in (target, links[target]):
            if source is None:
                continue
            train, held = ([part[target, source, command] for command in commands] for part in (first, second))
            counts = [sample.total() for sample in (*train, *held)]
            if min(counts) < 25:
                continue
            left, right = train
            positive = {word for word in group if left[word] / counts[0] > right[word] / counts[1]}
            if not positive or len(positive) == len(group):
                continue
            confirmed = [sum(sample[word] for word in positive) / n for sample, n in zip(held, counts[2:], strict=True)]
            if confirmed[0] - confirmed[1] >= .32:
                charts[target, source] = positive
    return charts


def conditional_responses(histories, model, path, charts, slots, drives, idle):
    start, stop, _, roles = model
    lookup = {word: index for index, group in enumerate(roles) for word in group}
    order = {index: position for position, index in enumerate(path)}
    adjacent = dict(zip(path[:-1], path[1:], strict=True))
    table = defaultdict(list)
    for observations, actions in histories:
        previous, pending = {}, {}
        categories = [observations[time] for time, _ in slots]
        for reading, action in zip(observations[start:stop], actions[start:stop], strict=True):
            target = lookup.get(reading)
            if target is None:
                return {}
            for measured in (target, adjacent.get(target)):
                chart = charts.get((target, measured))
                if chart is not None and measured in pending:
                    for edge, command in pending.pop(measured):
                        table[edge, categories[edge + 1], command].append(reading in chart)
            pending.pop(target, None)
            if action == idle:
                position = order[target]
                neighbours = []
                for edge in (position - 1, position):
                    if 0 <= edge < len(path) - 1:
                        source = path[edge] if edge < position else path[edge + 1]
                        earlier = previous.get(source)
                        if earlier in drives:
                            neighbours.append((edge, earlier))
                pending[target] = neighbours
            previous[target] = action
    return table


def edge_evidence(cohorts, slots, commands):
    evidence, supported = [], []
    for edge, (_, tokens) in enumerate(slots[1:]):
        values = []
        for rows in cohorts:
            trials = [[rows[edge, word, action] for action in commands] for word in tokens]
            if min(len(outcomes) for pair in trials for outcomes in pair) < 8:
                values.append(0.)
            else:
                forward, reverse = (mean(left) - mean(right) for left, right in trials)
                values.append(forward - reverse)
        evidence.append(tuple(values))
        if min(values) >= .18:
            supported.append(tokens[0])
        elif max(values) <= -.18:
            supported.append(tokens[1])
        else:
            supported.append(None)
    return tuple(evidence), tuple(supported)
