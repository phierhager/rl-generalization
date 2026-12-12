"""Fit independently checked categorical action models and query their agreement."""

from dataclasses import dataclass

import numpy as np

from wide_transfer.spatial_permutation import Permutation, fit_permutation


@dataclass(frozen=True)
class LandmarkSwap:
    shape: tuple[int, int]
    landmark: int
    displacement: tuple[int, int]
    movable: tuple[int, ...]
    blocked: tuple[int, ...]
    checked_boundary: bool

    def predict(self, observations):
        rows = observations.reshape(-1, observations.shape[-1])
        matches = rows == self.landmark
        source = matches.argmax(axis=1)
        height, width = self.shape
        x, y = source // width + self.displacement[0], source % width + self.displacement[1]
        inside = (x >= 0) & (x < height) & (y >= 0) & (y < width)
        destination = np.where(inside, x * width + y, source)
        indices = np.arange(len(rows))
        target = rows[indices, destination]
        move = inside & np.isin(target, np.asarray(self.movable, dtype=rows.dtype))
        stop = (inside & np.isin(target, np.asarray(self.blocked, dtype=rows.dtype))) | (~inside & self.checked_boundary)
        valid = (matches.sum(axis=1) == 1) & (move | stop)
        output = rows.copy()
        selecting = indices[move & valid]
        output[selecting, source[selecting]] = rows[selecting, destination[selecting]]
        output[selecting, destination[selecting]] = self.landmark
        return output.reshape(observations.shape), valid.reshape(observations.shape[:-1])


def changed_cells(observations):
    rows = []
    for before, after in observations:
        changed = np.flatnonzero(before != after)
        if len(changed) and (len(changed) != 2 or not np.array_equal(before[changed], after[changed[::-1]])):
            return None
        rows.append((before, after, changed))
    return rows


def swap_evidence(rows, landmark, shape, displacement):
    height, width = shape
    seen, boundary, moved = {}, False, False
    for before, after, changed in rows:
        source = np.flatnonzero(before == landmark)
        if len(source) != 1:
            return None
        x, y = divmod(int(source[0]), width)
        x, y = x + displacement[0], y + displacement[1]
        if not (0 <= x < height and 0 <= y < width):
            if len(changed):
                return None
            boundary = True
            continue
        destination = x * width + y
        action_moved = bool(len(changed))
        if action_moved and after[destination] != landmark:
            return None
        if action_moved and source[0] not in changed:
            return None
        label = int(before[destination])
        if label in seen and seen[label] != action_moved:
            return None
        seen[label] = action_moved
        moved |= action_moved
    return (seen, boundary) if moved else None


def fit_landmark_swaps(training, validation, shape):
    fit, check = changed_cells(training), changed_cells(validation)
    if fit is None or check is None:
        return []
    moves = [before[changed] for before, _, changed in fit if len(changed)]
    if not moves:
        return []
    possible = set.intersection(*(set(int(tile) for tile in move) for move in moves))
    _, width = shape
    models = []
    for label in sorted(possible):
        before, after, changed = next(row for row in fit if len(row[2]))
        source = divmod(int(changed[np.flatnonzero(before[changed] == label)[0]]), width)
        target = divmod(int(changed[np.flatnonzero(after[changed] == label)[0]]), width)
        displacement = (target[0] - source[0], target[1] - source[1])
        learned, verified = (swap_evidence(rows, label, shape, displacement) for rows in (fit, check))
        if learned is None or verified is None:
            continue
        first, first_boundary = learned
        second, second_boundary = verified
        shared = sorted(first.keys() & second.keys())
        if not shared or any(first[tile] != second[tile] for tile in shared):
            continue
        movable = tuple(tile for tile in shared if first[tile])
        if movable:
            models.append(LandmarkSwap(shape, label, displacement, movable,
                                       tuple(tile for tile in shared if not first[tile]), first_boundary and second_boundary))
    return models


@dataclass(frozen=True)
class Agreement:
    alternatives: tuple

    def predict(self, observations):
        prediction, valid = self.alternatives[0].predict(observations)
        for alternative in self.alternatives[1:]:
            response, confirmed = alternative.predict(observations)
            valid = valid & confirmed & (prediction == response).all(axis=-1)
        return prediction, valid


def fit_action(training, validation, shape):
    permutation, _ = fit_permutation(training, validation, shape[0] * shape[1])
    models = fit_landmark_swaps(training, validation, shape)
    if permutation is not None:
        models.insert(0, permutation)
    return Agreement(tuple(models)) if models else None


def action_record(agreement):
    rows = []
    for model in agreement.alternatives:
        if isinstance(model, Permutation):
            rows.append(dict(indices=model.indices.tolist(), sources=[np.flatnonzero(row).tolist() for row in model.allowed]))
        else:
            rows.append(dict(landmark=model.landmark, displacement=model.displacement, movable=model.movable,
                             blocked=model.blocked, checked_boundary=model.checked_boundary))
    return rows


def restore_action(rows, shape):
    models = []
    for row in rows:
        if "indices" in row:
            indices = np.asarray(row["indices"], dtype=np.intp)
            allowed = np.zeros((len(indices), len(indices)), dtype=bool)
            for destination, sources in enumerate(row["sources"]):
                allowed[destination, sources] = True
            models.append(Permutation(indices, allowed))
        else:
            models.append(LandmarkSwap(shape, row["landmark"], tuple(row["displacement"]), tuple(row["movable"]),
                                       tuple(row["blocked"]), row["checked_boundary"]))
    return Agreement(tuple(models))
