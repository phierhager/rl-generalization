"""Identify recurrent public roles while leaving unsupported readings unresolved."""

from collections import Counter, defaultdict
from unittest.mock import patch

from wide_transfer import public_frame_partition as exact
from wide_transfer import public_ordered_composition as composition
from wide_transfer import public_role_graph as graph


MIN_COVERAGE = .95
NOMINATE = composition.nominate
GRAPH_RESPONSE_COUNTS = graph.responses


def cooccurrences(frames, common):
    neighbours = defaultdict(set)
    for frame in frames:
        known = [word for word in frame if word in common]
        if len(known) != len(set(known)):
            return None
        for word in known:
            neighbours[word].update(other for other in known if other != word)
    return neighbours


def forced_assignments(conflicts, anchors, common):
    assigned = {word: role for role, word in enumerate(anchors)}
    unresolved = common - set(assigned)
    roles = set(assigned.values())
    while unresolved:
        forced = {}
        for word in unresolved:
            supported = roles - {assigned[other] for other in conflicts[word] if other in assigned}
            if not supported:
                return {}
            if len(supported) == 1:
                forced[word] = supported.pop()
        if not forced:
            break
        for word, role in forced.items():
            if any(forced.get(other) == role for other in conflicts[word]):
                return {}
        assigned.update(forced)
        unresolved -= forced.keys()
    return assigned


def partial_roles(train, held):
    counts = [Counter(word for frame in batch for word in frame) for batch in (train, held)]
    common = {word for word in counts[0].keys() & counts[1].keys() if min(c[word] for c in counts) >= 2}
    if not common or len(common) > exact.MAX_WORDS:
        return ()
    possible = [frame for frame in train if all(word in common for word in frame)]
    if not possible:
        return ()
    anchors = max(possible, key=lambda frame: min(count[word] for word in frame for count in counts))
    if len(set(anchors)) != len(anchors):
        return ()
    conflicts = [cooccurrences(batch, common) for batch in (train, held)]
    if any(part is None for part in conflicts):
        return ()
    first, second = (forced_assignments(part, anchors, common) for part in conflicts)
    agreed = {word: role for word, role in first.items() if second.get(word) == role}
    if any(sum(count[word] for word in agreed) < MIN_COVERAGE * count.total() for count in counts):
        return ()
    return tuple(tuple(sorted(word for word, assignment in agreed.items() if assignment == role))
                 for role in range(len(anchors)))


def fit(paths):
    if len(paths) < 4 or len({len(path) for path in paths}) != 1:
        return ()
    candidates = []
    for start, stop in exact.intervals(paths):
        for period in range(2, min(17, stop - start)):
            if (stop - start) % period:
                continue
            train, held = (exact.blocks(paths[fold::2], start, stop, period) for fold in (0, 1))
            if roles := partial_roles(train, held):
                candidates.append((start, stop, period, roles))
    return candidates[0] if len(candidates) == 1 else ()


def complete_fragments(histories, model):
    """Keep consecutive resolved frames without bridging an unresolved frame."""
    start, stop, period, groups = model
    role = {word: index for index, words in enumerate(groups) for word in words}
    expected = set(role.values())
    for path, commands in histories:
        first = None
        for time in range(start, stop + period, period):
            words = path[time:time + period]
            if time < stop and {role.get(word) for word in words} == expected and len(words) == period:
                if first is None:
                    first = time
            elif first is not None:
                yield path[:start] + path[first:time], commands[:start] + commands[first:time]
                first = None


def restore_single_role(histories, model, missing_words):
    start, stop, period, groups = model
    role = {word: index for index, words in enumerate(groups) for word in words}
    expected = set(role.values())
    for path, commands in histories:
        restored = list(path)
        for time in range(start, stop, period):
            frame = path[time:time + period]
            reading_roles = tuple(role.get(word) for word in frame)
            present = set(reading_roles)
            if len(present) == period and None in present:
                absent, = expected - present
                restored[time + reading_roles.index(None)] = missing_words[absent]
        yield tuple(restored), commands


def response_counts(histories, model, *, recover_single=False):
    if not recover_single:
        return GRAPH_RESPONSE_COUNTS(complete_fragments(histories, model), model)
    # Infer the missing visit's identity from the rest of its frame after the reset.
    # Its assigned command is usable, while its unmeasured reading remains absent.
    missing = tuple(object() for _ in model[-1])
    groups = tuple((*words, mark) for words, mark in zip(model[-1], missing, strict=True))
    augmented = (*model[:3], groups)
    restored = restore_single_role(histories, model, missing)
    counts = GRAPH_RESPONSE_COUNTS(complete_fragments(restored, augmented), augmented)
    for outcomes in counts.values():
        for mark in missing:
            outcomes.pop(mark, None)
    return counts


def nominate(source, responses, commands, idle, seed, *, model=None, recover_single=False):
    """Use only intact stretches of each independent response cohort."""
    if not model:
        return [], dict(graph=False)
    conditional_counts = graph.conditional_responses

    def observed(histories, frame):
        return response_counts(histories, frame, recover_single=recover_single)

    def conditional(histories, frame, *args):
        return conditional_counts(complete_fragments(histories, frame), frame, *args)

    with patch.multiple(graph, responses=observed, conditional_responses=conditional):
        return NOMINATE(source, responses, commands, idle, seed, model=model)
