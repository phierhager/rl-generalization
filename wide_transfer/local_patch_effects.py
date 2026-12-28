"""Fit independently checked updates around a unique public landmark."""

from collections import Counter
from dataclasses import dataclass

import numpy as np


MIN_CHANGED = 4
MAX_MARKERS = 6
PATCH_RADIUS = 2
OUTSIDE = -1


def unique(board, marker):
    cells = np.flatnonzero(board == marker)
    return int(cells[0]) if len(cells) == 1 else None


def offsets_at(center, cells, width):
    row, col = divmod(center, width)
    return {(int(cell) // width - row, int(cell) % width - col) for cell in cells}


def patch_indices(center, shape, offsets):
    height, width = shape
    row, col = divmod(center, width)
    return tuple((row + dr) * width + col + dc if 0 <= row + dr < height and 0 <= col + dc < width else OUTSIDE
                 for dr, dc in offsets)


def key(board, indices):
    return tuple(OUTSIDE if cell == OUTSIDE else int(board[cell]) for cell in indices)


def table(rows, marker, shape, offsets):
    responses, ambiguous = {}, set()
    footprint = set(offsets)
    for before, after, changed in rows:
        center = unique(before, marker)
        if center is None:
            continue
        indices = patch_indices(center, shape, offsets)
        observed = key(before, indices)
        if offsets_at(center, changed, shape[1]) - footprint:
            ambiguous.add(observed)
            continue
        output = key(after, indices)
        if responses.setdefault(observed, output) != output:
            ambiguous.add(observed)
    return {context: outcome for context, outcome in responses.items() if context not in ambiguous}


@dataclass(frozen=True)
class Template:
    marker: int
    offsets: tuple
    responses: dict

    def apply(self, board, shape):
        center = unique(board, self.marker)
        if center is None:
            return None
        indices = patch_indices(center, shape, self.offsets)
        replacement = self.responses.get(key(board, indices))
        if replacement is None:
            return None
        prediction = board.copy()
        for cell, value in zip(indices, replacement, strict=True):
            if cell != OUTSIDE:
                prediction[cell] = value
        return prediction


@dataclass(frozen=True)
class LocalEffect:
    shape: tuple
    templates: tuple

    def predict(self, observations):
        flat = observations.reshape(-1, self.shape[0] * self.shape[1])
        resize = observations.shape[:-1]
        predictions = flat.copy()
        accepted = np.zeros(len(flat), dtype=bool)
        for index, board in enumerate(flat):
            applicable = [response for rule in self.templates if (response := rule.apply(board, self.shape)) is not None]
            if applicable and all(np.array_equal(response, applicable[0]) for response in applicable[1:]):
                accepted[index] = True
                predictions[index] = applicable[0]
        return predictions.reshape(observations.shape), accepted.reshape(resize)


def fit_local(training, validation, shape):
    fitted = [(before, after, np.flatnonzero(before != after)) for before, after in training]
    checked = [(before, after, np.flatnonzero(before != after)) for before, after in validation]
    votes = Counter()
    for before, _, changed in fitted:
        for marker in set(map(int, before[changed])):
            if unique(before, marker) is not None:
                votes[marker] += 1
    templates = []
    for marker, votes_for_marker in sorted(votes.items(), key=lambda item: (-item[1], item[0]))[:MAX_MARKERS]:
        if votes_for_marker < MIN_CHANGED:
            break
        offsets = {(0, 0)}
        for before, _, changed in fitted:
            center = unique(before, marker)
            if center is not None and center in changed:
                offsets.update(offsets_at(center, changed, shape[1]))
        if len(offsets) <= 1 or any(max(abs(row), abs(col)) > PATCH_RADIUS for row, col in offsets):
            continue
        offsets = tuple(sorted(offsets))
        discovery = table(fitted, marker, shape, offsets)
        verification = table(checked, marker, shape, offsets)
        shared = {context: value for context, value in discovery.items() if verification.get(context) == value}
        if any(context != value for context, value in shared.items()):
            templates.append(Template(marker, offsets, shared))
    return LocalEffect(shape, tuple(templates)) if templates else None
