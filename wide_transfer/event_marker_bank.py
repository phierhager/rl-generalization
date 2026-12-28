"""Choose public event rules by the distinct decisions they imply."""

from collections import defaultdict
from statistics import mean

from wide_transfer.event_timed_repair import EVENT, MINIMUM_OCCURRENCES, compile_program


def ranked_patterns(paths, window, slot):
    """Rank all eligible public transitions by the original occurrence criterion."""
    low, high = window
    distances = defaultdict(list)
    for path in paths:
        first = {}
        for age in range(low, min(high + 1, len(path))):
            before, after = path[age - 1:age + 1]
            if before != after:
                for pattern in (('enter', after), ('leave', before)):
                    first.setdefault(pattern, abs(age - slot))
        for pattern, distance in first.items():
            distances[pattern].append(distance)
    eligible = [pattern for pattern, ages in distances.items() if len(ages) >= MINIMUM_OCCURRENCES]
    return tuple(sorted(eligible, key=lambda pattern: (-len(distances[pattern]), mean(distances[pattern]), pattern)))


def decision(policy, path, horizon):
    """Replay the proposed rule on the common logged prefix until its first event."""
    if not path:
        return None
    context = policy.start(path[0])
    for age in range(len(path)):
        remaining = horizon - age
        if policy.matches(context):
            action = policy.replacement(context, remaining)
            return (age, action) if action is not None else None
        if age + 1 < len(path):
            action = policy.action(context, remaining)
            context = policy.advance(context, action, path[age + 1])
    return None


def diverse_patterns(reference, plan, horizon, paths, window, width):
    """Cover different observed command changes with the same number of proposals."""
    ranked = ranked_patterns(paths, window, plan[-1][0])
    if len(ranked) <= width:
        return ranked
    available = {}
    for pattern in ranked:
        program = (plan, (EVENT, *window, *pattern))
        policy = compile_program(reference, program, horizon).base
        available[pattern] = {(index, *change) for index, path in enumerate(paths)
                              if (change := decision(policy, path, horizon)) is not None}
    covered, selected = set(), []
    for _ in range(width):
        pattern = max(available, key=lambda item: len(available[item] - covered))
        selected.append(pattern)
        covered.update(available.pop(pattern))
    return tuple(selected)
