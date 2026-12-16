"""Extend policy screening when the initial allocation misses a candidate."""

from statistics import mean

from wide_transfer.core import episode, select


def screen_with_coverage(environment, candidates, initial_limit, extended_limit):
    selected, scores = select(environment, candidates, initial_limit)
    if all(scores.values()):
        return selected, scores
    cap = environment.interface.horizon + 1
    while environment.spent + cap <= extended_limit:
        name = min(scores, key=lambda proposed: len(scores[proposed]))
        scores[name].append(episode(environment, extended_limit, candidates[name]).returned)
    selected = max(scores, key=lambda candidate: mean(scores[candidate]) if scores[candidate] else -1)
    return selected, scores
