"""Rank changed public observations after the predecessor has settled."""

from collections import Counter

from wide_transfer.feedback_composition import resolved


def observed_entries(discovery, base, start):
    """Count how many resets enter each eligible cue and rank repeated entries."""
    counts, visits = Counter(), Counter()
    for initial, steps, _ in discovery:
        context = base.representation.start(initial)
        previous = reading = initial
        entered = set()
        for age, (remaining, command, outcome) in enumerate(steps):
            if age >= start and remaining > 1 and resolved(base, context, age):
                visits[reading] += 1
                if reading != previous:
                    entered.add(reading)
            previous, reading = reading, outcome[0]
            context = base.representation.advance(context, command, reading)
        counts.update(entered)
    return counts, tuple(sorted(counts, key=lambda cue: (-counts[cue], visits[cue], cue)))
