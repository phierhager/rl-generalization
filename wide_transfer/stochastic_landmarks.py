"""Identify state-conditional local effects in the presence of action slips."""

from collections import Counter

import numpy as np

from wide_transfer.spatial_hypotheses import Agreement, LandmarkSwap
from wide_transfer.stochastic_effects import calibrate_responses, modal_effect


def proposals(rows, shape):
    width = shape[1]
    votes = Counter()
    for before, after in rows:
        changed = np.flatnonzero(before != after)
        if len(changed) != 2 or not np.array_equal(before[changed], after[changed[::-1]]):
            continue
        for origin, target in (changed, changed[::-1]):
            row, col = divmod(int(origin), width)
            next_row, next_col = divmod(int(target), width)
            votes[int(before[origin]), next_row - row, next_col - col] += 1
    return votes


def majority_by_destination(rows, shape, landmark, offset):
    height, width = shape
    total, move, stay = Counter(), Counter(), Counter()
    for before, after in rows:
        sources = np.flatnonzero(before == landmark)
        if len(sources) != 1:
            continue
        source = int(sources[0])
        x, y = divmod(source, width)
        x, y = x + offset[0], y + offset[1]
        if not (0 <= x < height and 0 <= y < width):
            total[None] += 1
            stay[None] += np.array_equal(before, after)
            continue
        destination = x * width + y
        label = int(before[destination])
        total[label] += 1
        unchanged = np.array_equal(before, after)
        stay[label] += unchanged
        if not unchanged:
            changed = np.flatnonzero(before != after)
            move[label] += len(changed) == 2 and source in changed and destination in changed and (
                after[source] == label and after[destination] == landmark)
    effect = {}
    for label, count in total.items():
        if count >= 2:
            if move[label] > 0.6 * count:
                effect[label] = True
            elif stay[label] > 0.6 * count:
                effect[label] = False
    return effect


def candidate_landmarks(first, second, shape):
    votes = [proposals(rows, shape) for rows in (first, second)]
    common = [key for key, count in votes[0].items() if min(count, votes[1][key]) >= 3]
    common.sort(key=lambda key: (-min(vote[key] for vote in votes), key))
    for label, dx, dy in common[:8]:
        left, right = (majority_by_destination(rows, shape, label, (dx, dy)) for rows in (first, second))
        shared = {key: left[key] for key in left.keys() & right.keys() if left[key] == right[key]}
        movable = tuple(sorted(key for key, state in shared.items() if state))
        blocked = tuple(sorted(key for key, state in shared.items() if key is not None and not state))
        if movable:
            yield LandmarkSwap(shape, label, (dx, dy), movable, blocked, None in shared)


def matched_fraction(effect, observations):
    before, after = observations
    prediction, found = effect.predict(before)
    return float(np.mean(found & (prediction == after).all(axis=1)))


def conditional_effect(first, second, shape):
    candidates = [Agreement((modal_effect(first), modal_effect(second))), *candidate_landmarks(first, second, shape)]
    arrays = [tuple(np.asarray(column) for column in zip(*rows, strict=True)) for rows in (first, second)]
    ranks = [min(matched_fraction(candidate, data) for data in arrays) for candidate in candidates]
    best = max(ranks)
    return Agreement(tuple(candidate for candidate, quality in zip(candidates, ranks, strict=True) if quality == best))


def checked_conditional_responses(first, second, calibration, actions, shape):
    if not actions:
        return {}
    effects = {action: conditional_effect(first[action], second[action], shape) for action in actions
               if min(len(first[action]), len(second[action])) >= 3}
    return calibrate_responses(effects, calibration, len(actions))
