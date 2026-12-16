"""Propose a relabeling that preserves an archived readout's positional evidence."""

from collections import Counter, defaultdict
from itertools import permutations

from wide_transfer import acquired_readout_roles as readout
from wide_transfer import contextual_readout_contrasts as pooled
from wide_transfer import readout_history_contrasts as history
from wide_transfer.persistent_event_feedback import readings


MAX_ALPHABET = 4
TAGS = frozenset((history.TAG, pooled.TAG))


def packet_sequences(trial, roles, passive):
    """Attribute a unique nonpassive token to each checked response window."""
    by_cue = {role.cue: (index, role) for index, role in enumerate(roles)}
    path = readings(trial)
    windows = []
    owners = Counter()
    for time, (cue, (_, action, _)) in enumerate(zip(path, trial.trace, strict=True)):
        if cue not in by_cue:
            continue
        index, role = by_cue[cue]
        if action != role.command or time + max(role.delays) >= len(path):
            continue
        positions = (time + lag for lag in role.delays)
        occupied = tuple(position for position in positions if path[position] not in passive)
        windows.append((index, occupied))
        owners.update(occupied)
    histories = [[] for _ in roles]
    for index, locations in windows:
        usable = [position for position in locations if owners[position] == 1]
        if len(usable) == 1:
            histories[index].append(path[usable[0]])
    return tuple(tuple(sequence) for sequence in histories)


def profiles(episodes):
    """Count how often each token appeared first, inside, and last within its source."""
    counts = defaultdict(Counter)
    for histories in episodes:
        for index, tokens in enumerate(histories):
            for slot, token in enumerate(tokens):
                position = (slot == 0, slot == len(tokens) - 1)
                counts[index, token][position] += 1
    return counts


def align(roles, old, current):
    maps = []
    separated = set()
    positions = ((True, False), (False, False), (False, True), (True, True))
    for index, role in enumerate(roles):
        tokens = tuple(sorted(token for owner, token in current if owner == index))
        if (not 2 <= len(tokens) == len(role.tokens) <= MAX_ALPHABET or separated.intersection(tokens)
                or any((index, token) not in old for token in role.tokens)):
            return ()
        separated.update(tokens)
        if tokens == tuple(sorted(role.tokens)):
            maps.append(dict(zip(tokens, tokens, strict=True)))
            continue
        before = [tuple(old[index, token][p] / old[index, token].total() for p in positions) for token in role.tokens]
        after = {token: tuple(current[index, token][p] / current[index, token].total() for p in positions)
                 for token in tokens}

        def discrepancy(assignment):
            return sum((earlier - later) ** 2 for shape, token in zip(before, assignment, strict=True)
                       for earlier, later in zip(shape, after[token], strict=True))

        choice = min(permutations(tokens), key=discrepancy)
        maps.append(dict(zip(role.tokens, choice, strict=True)))
    return tuple(maps)


def translate(rules, relabeling):
    """Apply sourcewise token bijections to the archived decoder's supported keys."""
    (header, empty), *decisions = rules
    tag, mode, codes, passive, *payload = header
    if tag not in TAGS or len(codes) != len(relabeling):
        raise ValueError('alphabet transport requires the complete archived readout scope')
    roles = tuple(readout.Role(*code) for code in codes)
    new_codes = tuple((role.cue, role.command, role.delays, tuple(sorted(mapping.values())))
                      for role, mapping in zip(roles, relabeling, strict=True))

    def projected(key):
        if tag == history.TAG:
            cue, group = key
            mapped = [(role, tuple(relabeling[role][token] for token in sequence)) for role, sequence in group]
            if mode == 'counts':
                mapped = [(role, tuple(sorted(sequence))) for role, sequence in mapped]
            return cue, tuple(mapped)
        if len(key) == 3:
            cue, role, token = key
            return cue, role, relabeling[role][token]
        if len(key) == 5:
            cue, first, earlier, second, later = key
            return cue, first, relabeling[first][earlier], second, relabeling[second][later]
        return key

    coefficients = tuple(sorted(((action, projected(key)), weight) for (action, key), weight in payload[-1]))
    if tag == pooled.TAG:
        markers, corrections, _ = payload
        alignment = tuple(sorted(((role, context, relabeling[role][token]), relabeling[role][mapped])
                                 for (role, context, token), mapped in corrections))
        payload = (markers, alignment, coefficients)
    else:
        payload = (coefficients,)
    return (((tag, mode, new_codes, passive, *payload), empty), *decisions)
