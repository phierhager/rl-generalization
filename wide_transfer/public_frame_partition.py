"""Find recurring observation roles by their count in independently checked frames."""

from collections import Counter


MAX_STATES, MAX_WORDS = 20000, 96


def intervals(paths):
    spans, start = [], None
    for time, column in enumerate(zip(*paths, strict=True)):
        dynamic = len(set(column[::2])) > 3 and len(set(column[1::2])) > 3
        if dynamic and start is None:
            start = time
        elif not dynamic and start is not None:
            spans.append((start, time))
            start = None
    if start is not None:
        spans.append((start, len(paths[0])))
    return tuple(span for span in spans if span[1] - span[0] >= 12)


def blocks(paths, start, stop, period):
    return [path[at:at + period] for path in paths for at in range(start, stop, period)]


def exact_roles(train, held):
    """Return the unique partition with one member of every role per frame."""
    words = {word for frame in train for word in frame}
    if not words or len(words) > MAX_WORDS or any(len(frame) != len(set(frame)) for frame in train + held):
        return ()
    masks = dict.fromkeys(words, 0)
    for index, frame in enumerate(train):
        for word in frame:
            masks[word] |= 1 << index
    counts = Counter(word for frame in held for word in frame)
    if set(counts) != words or min(counts.values()) < 2 or min(mask.bit_count() for mask in masks.values()) < 2:
        return ()
    candidates, visited = [], 0

    def cover(remaining, group):
        nonlocal visited
        visited += 1
        if visited > MAX_STATES:
            return
        if not remaining:
            member = frozenset(group)
            if all(sum(word in member for word in frame) == 1 for frame in held):
                candidates.append(tuple(sorted(group)))
            return
        # A role must supply one observation in the earliest uncovered frame.
        first = (remaining & -remaining).bit_length() - 1
        for word in train[first]:
            mask = masks[word]
            if mask & remaining == mask:
                cover(remaining ^ mask, (*group, word))

    cover((1 << len(train)) - 1, ())
    if visited > MAX_STATES or len(candidates) != len(train[0]):
        return ()
    members = [word for group in candidates for word in group]
    if len(members) != len(words) or set(members) != words:
        return ()
    return tuple(sorted(candidates))


def fit(paths):
    if len(paths) < 4 or len({len(path) for path in paths}) != 1:
        return ()
    options = []
    for start, stop in intervals(paths):
        for period in range(2, min(17, stop - start)):
            if (stop - start) % period:
                continue
            train, held = (blocks(paths[fold::2], start, stop, period) for fold in (0, 1))
            if roles := exact_roles(train, held):
                options.append((start, stop, period, roles))
    return options[0] if len(options) == 1 else ()
