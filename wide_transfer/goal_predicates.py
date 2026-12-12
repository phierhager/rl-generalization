"""Infer small, checked goal conditions from categorical success observations."""

from dataclasses import dataclass

import numpy as np


MAX_PREDICATES = 6
MAX_FALSE_MATCH = 0.01


@dataclass(frozen=True)
class Predicate:
    label: int
    position: int | None = None
    minimum_count: int = 1

    def deficit(self, boards):
        if self.position is not None:
            return (boards[:, self.position] != self.label).astype(int)
        count = np.sum(boards == self.label, axis=1)
        return np.maximum(0, self.minimum_count - count)


@dataclass(frozen=True)
class Goal:
    predicates: tuple

    def deficit(self, boards):
        values = np.zeros(len(boards), dtype=int)
        for predicate in self.predicates:
            values += predicate.deficit(boards)
        return values


def eligible(positive):
    for label in np.unique(positive[0]):
        minimum = int(np.sum(positive == label, axis=1).min())
        if minimum:
            yield Predicate(int(label), minimum_count=minimum)
    unanimous = np.flatnonzero(np.all(positive == positive[0], axis=0))
    for cell in unanimous:
        yield Predicate(int(positive[0, cell]), position=int(cell))


def fit_conjunction(positive, negative):
    choices = list(eligible(positive))
    exclusions = np.asarray([predicate.deficit(negative) > 0 for predicate in choices], dtype=bool)
    unmatched = np.ones(len(negative), dtype=bool)
    clauses = []
    for _ in range(min(MAX_PREDICATES, len(choices))):
        marginal = np.sum(exclusions & unmatched, axis=1)
        best = int(marginal.argmax())
        if not marginal[best]:
            break
        clauses.append(choices[best])
        unmatched &= ~exclusions[best]
        if unmatched.mean() <= MAX_FALSE_MATCH:
            break
    return Goal(tuple(clauses)) if clauses else None


def fit_goal(folds):
    if any(len(positive) < 2 or not len(negative) for positive, negative in folds):
        return None
    proposals = [fit_conjunction(*fold) for fold in folds]
    if any(item is None for item in proposals):
        return None
    candidates = []
    for goal in proposals:
        validation = [float((goal.deficit(negative) == 0).mean()) for _, negative in folds]
        retained = all((goal.deficit(positive) == 0).all() for positive, _ in folds)
        if retained and max(validation) <= MAX_FALSE_MATCH:
            candidates.append((max(validation), len(goal.predicates), goal))
    return min(candidates, key=lambda candidate: candidate[:2])[2] if candidates else None
