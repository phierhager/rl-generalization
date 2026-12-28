"""Learn a portable goal-relative state from repeatable spatial contrasts."""

from collections import Counter, defaultdict
from math import log
from statistics import mean

import numpy as np

from wide_transfer.encoding import category


class SpatialToken(int):
    """Keep the ordinary observation ID and a public spatial readout."""

    def __new__(cls, token, grid, direction=0, instruction=""):
        value = super().__new__(cls, token)
        cells = np.asarray(grid)
        if cells.ndim == 2:
            cells = cells[..., None]
        if cells.ndim != 3 or not np.issubdtype(cells.dtype, np.integer):
            raise ValueError("a spatial view requires a rectangular categorical array")
        fields, positions = np.unique(cells.reshape(-1, cells.shape[-1]), axis=0, return_inverse=True)
        codes = np.array([category(field) for field in fields], dtype=np.uint64)
        value.view = codes[positions].reshape(cells.shape[:2]), int(direction), frozenset(instruction.lower().split())
        return value


def scores(negative, positive, anchor):
    counts = [defaultdict(Counter), defaultdict(Counter)]
    for group, samples in zip(counts, (negative, positive), strict=True):
        for image, _, words in samples:
            tile = int(image[anchor])
            for word in (*words, ""):
                group[word][tile] += 1
    evidence = {}
    for word in counts[0].keys() & counts[1].keys():
        null, goal = (group[word] for group in counts)
        background, successes = sum(null.values()), sum(goal.values())
        if successes < 3:
            continue
        evidence[word] = {tile: log((count + 1) / (successes + 4)) - log((null[tile] + 1) / (background + 4))
                          for tile, count in goal.items() if count >= 2}
    return evidence


def tile_score(tile, words, evidence):
    common = evidence.get("", {}).get(tile, 0.0)
    adjusted = [evidence[word].get(tile, 0.0) - common for word in words if word in evidence]
    return common + (max(0.0, max(adjusted)) if adjusted else 0.0)


class GoalProjection:
    def __init__(self, folds):
        self.anchor, self.contrast = None, 0.0
        if any(not negative or len(positive) < 3 for negative, positive in folds):
            return
        self.shape = folds[0][1][0][0].shape
        for anchor in np.ndindex(self.shape):
            gaps = []
            for training, validation in (folds, folds[::-1]):
                learned = scores(*training, anchor)
                values = [mean(tile_score(int(image[anchor]), words, learned) for image, _, words in group)
                          for group in validation]
                gaps.append(values[1] - values[0])
            if min(gaps) > self.contrast:
                self.anchor, self.contrast = anchor, min(gaps)
        if self.anchor is not None:
            self.evidence = scores([item for fold in folds for item in fold[0]],
                                   [item for fold in folds for item in fold[1]], self.anchor)

    def record(self):
        return dict(anchor=self.anchor, contrast=self.contrast,
                    evidence=[(word, sorted(values.items())) for word, values in sorted(self.evidence.items())])

    @classmethod
    def restore(cls, record):
        projection = cls.__new__(cls)
        projection.anchor = tuple(record["anchor"])
        projection.contrast = record["contrast"]
        projection.evidence = {word: dict(values) for word, values in record["evidence"]}
        return projection

    def token(self, readout, neighborhood):
        if self.anchor is None:
            return 0
        cells, direction, words = readout
        ratings = {int(tile): tile_score(int(tile), words, self.evidence) for tile in np.unique(cells)}
        ax, ay = self.anchor
        matches = [(ratings[int(cells[x, y])], abs(x - ax) + abs(y - ay), x - ax, y - ay)
                   for x, y in np.ndindex(cells.shape) if ratings[int(cells[x, y])] > 0.60]
        goal = min(matches, key=lambda match: (-match[0], match[1]))[2:] if matches else ()
        local = cells[max(0, ax - 1):ax + 2, max(0, ay - 1):ay + 2].tolist() if neighborhood else ()
        return category((goal, direction, local))


