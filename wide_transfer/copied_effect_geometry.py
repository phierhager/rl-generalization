"""Factor writable patches across the two commands in a checked operation."""

from dataclasses import dataclass

import numpy as np


def packed(bits):
    return sum(1 << index for index, bit in enumerate(bits) if bit)


def patches(immutable, width):
    local = np.arange(width * width).reshape(width, width)
    symmetries = [np.rot90(layout, turn).ravel() for layout in (local, local[::-1]) for turn in range(4)]
    offsets = [start for start in range(len(immutable) - local.size + 1) if immutable[start:start + local.size].all()]
    return np.unique(np.asarray([start + symmetry for start in offsets for symmetry in symmetries]), axis=0)


def placements(side, width):
    grid = np.arange(side * side).reshape(side, side)
    return np.asarray([grid[row:row + width, col:col + width].ravel()
                       for row in range(side - width + 1) for col in range(side - width + 1)])


def relations(records, board, written, sources, poses):
    relations, flags = {}, {}
    outside = np.setdiff1d(written, board)
    for (first, second), group in records.items():
        valid = [(before, after) for fold, before, after, _ in group if fold != 2 and np.any(after[board] > before[board])]
        if not valid:
            continue
        possible = np.ones((len(sources), len(poses)), dtype=bool)
        for before, after in valid:
            read = before[sources]
            changed = after[board] > before[board]
            placed = changed[poses]
            compatible = (read[:, None, :] == placed).all(axis=2) & (placed.sum(axis=1) == changed.sum())
            possible &= compatible
            flags.setdefault(first, set()).add(tuple(outside[(after[outside] > before[outside])]))
        relations[first, second] = possible
    contradicted = {a for (a, _), pair in relations.items() if not pair.any()} | {a for a, seen in flags.items() if len(seen) != 1}
    return {pair: matches for pair, matches in relations.items() if pair[0] not in contradicted}, flags


def constrain(pairs, sources, poses):
    pieces = {first: np.ones(len(sources), dtype=bool) for first, _ in pairs}
    positions = {second: np.ones(len(poses), dtype=bool) for _, second in pairs}
    while True:
        before = sum(domain.sum() for group in (pieces, positions) for domain in group.values())
        for (first, second), eligible in pairs.items():
            piece, position = pieces[first], positions[second]
            joint = eligible & piece[:, None] & position
            if not joint.any():
                return {}, {}
            piece &= joint.any(axis=1)
            position &= joint.any(axis=0)
        after = sum(domain.sum() for group in (pieces, positions) for domain in group.values())
        if before == after:
            return pieces, positions


@dataclass(frozen=True)
class Geometry:
    sources: np.ndarray
    poses: np.ndarray
    board: np.ndarray
    written: np.ndarray
    pieces: dict
    positions: dict
    flags: dict

    def predict(self, values, first, second):
        parts, places = self.pieces[first], self.positions[second]
        patch = values[self.sources[parts]]
        if not np.isin(patch, (0, 1)).all() or not (patch == patch[0]).all():
            return None
        indices = self.board[self.poses[places][:, patch[0] == 1]]
        if not len(indices) or not (np.sort(indices, axis=1) == np.sort(indices[0])).all():
            return None
        return packed(np.isin(self.written, (*indices[0], *self.flags[first])))

    def options(self, fields):
        return tuple(((a, b), mask) for a in self.pieces for b in self.positions if (mask := self.predict(fields, a, b)))

    def check(self, records):
        checked = 0
        for (a, b), group in records.items():
            if a not in self.pieces or b not in self.positions:
                continue
            for fold, before, after, terminal in group:
                if fold != 2:
                    continue
                mask = self.predict(before, a, b)
                if mask is None:
                    continue
                observed = packed(after[self.written] > before[self.written])
                if observed:
                    if mask != observed:
                        return 0
                    checked += 1
                elif terminal and not mask & packed(before[self.written]):
                    return 0
        return checked


def fit_geometry(records, written, immutable):
    models = []
    if not len(written):
        return None, 0
    for side in range(3, min(8, int(len(written)**.5)) + 1):
        for start in range(written[0], written[-1] - side * side + 2):
            board = np.arange(start, start + side * side)
            if not np.isin(board, written).all():
                continue
            for width in range(2, min(4, side - 1) + 1):
                sources = patches(immutable, width)
                if not len(sources):
                    continue
                poses = placements(side, width)
                edges, flags = relations(records, board, written, sources, poses)
                pieces, positions = constrain(edges, sources, poses)
                if len(pieces) >= 2 and len(positions) >= 2:
                    model = Geometry(sources, poses, board, written, pieces, positions,
                                     {key: next(iter(flags[key])) for key in pieces})
                    models.append(((len(edges), len(pieces), len(positions), side), model))
    if not models:
        return None, 0
    _, model = max(models, key=lambda entry: entry[0])
    valid = model.check(records)
    return (model, valid) if valid >= 8 else (None, 0)
