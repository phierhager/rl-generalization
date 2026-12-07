"""Infer a finite motion law and its observation coordinates from transitions."""

from dataclasses import dataclass
from itertools import combinations

import numpy as np


MIN_FIT, MIN_CHECK = 8, 4
MIN_SIDE, MAX_SIDE = 2, 8
UNIT = ((-1, 0), (0, 1), (1, 0), (0, -1))


@dataclass(frozen=True)
class Raster:
    axes: tuple
    shape: tuple
    offset: int
    free: tuple
    commands: tuple
    ambiguous: tuple = ()

    def cells(self, vector):
        height, width = self.shape
        return np.isin(vector[..., self.offset:self.offset + height * width], self.free)

    def positions(self, vector):
        return vector[..., self.axes].astype(int)

    def permits(self, open_cells, positions):
        height, width = self.shape
        row, col = np.moveaxis(positions, -1, 0)
        bounded = (row >= 0) & (row < height) & (col >= 0) & (col < width)
        flat = np.clip(row * width + col, 0, height * width - 1)
        return bounded & np.take_along_axis(open_cells, flat, axis=-1)


def command_motion(before, after, commands, viable, fold):
    """Accept only effects consistent under separate protected observations."""
    valid = before[viable]
    delta = after[viable] - valid
    changes = {}
    for column in range(valid.shape[1]):
        values = np.unique(valid[:, column])
        if not 2 < len(values) <= MAX_SIDE or values.min() < 0 or not np.equal(values, np.round(values)).all():
            continue
        profiles = {}
        for action in sorted(set(commands)):
            fit = (commands[viable] == action) & (fold[viable] == 0)
            check = (commands[viable] == action) & (fold[viable] == 1)
            options = np.unique(delta[fit, column])
            if fit.sum() >= MIN_FIT and check.sum() >= MIN_CHECK and len(options) == 1 and abs(options[0]) <= 1:
                if np.equal(delta[check, column], options[0]).all():
                    profiles[int(action)] = int(options[0])
        if {-1, 1} <= set(profiles.values()):
            changes[column] = profiles
    return changes


def coordinate_pairs(changes):
    pairs = []
    for first, second in combinations(sorted(changes), 2):
        columns = changes[first], changes[second]
        commands = {action: (columns[0][action], columns[1][action]) for action in columns[0].keys() & columns[1].keys()}
        if set(commands.values()) == set(UNIT):
            pairs.append(((first, second), commands))
    return independent_pairs(pairs)


def conditional_pairs(before, after, commands, fold):
    """Learn a moving component's effect even when another component fails."""
    deltas = after - before
    candidates = []
    for column in range(before.shape[1]):
        values = np.unique(before[fold == 0, column])
        steps = set(deltas[fold == 0, column])
        if (2 < len(values) <= MAX_SIDE and values.min() >= 0 and np.equal(values, np.round(values)).all()
                and {-1., 1.} <= steps <= {-1., 0., 1.}):
            candidates.append(column)
    pairs = []
    for pair in combinations(candidates, 2):
        response = deltas[:, pair]
        moved = response.any(axis=1)
        profile = {}
        for command in sorted(set(commands)):
            fit = (commands == command) & moved & (fold == 0)
            check = (commands == command) & moved & (fold == 1)
            values = np.unique(response[fit], axis=0)
            if fit.sum() >= MIN_FIT and check.sum() >= MIN_CHECK and len(values) == 1:
                change = tuple(values[0])
                if change in UNIT and np.equal(response[check], change).all():
                    profile[int(command)] = tuple(map(int, change))
        if set(profile.values()) == set(UNIT):
            pairs.append((pair, profile))
    return independent_pairs(pairs)


def independent_pairs(pairs):
    # Keep the largest set of distinct pairs with the greatest shared command support.
    best, rank = (), (0, 0)
    for size in range(1, min(3, len(pairs)) + 1):
        for chosen in combinations(pairs, size):
            axes, commands = zip(*chosen, strict=True)
            distinct = {column for pair in axes for column in pair}
            shared = set.intersection(*(set(lookup) for lookup in commands))
            if len(distinct) != 2 * size or any({lookup[item] for item in shared} != set(UNIT) for lookup in commands):
                continue
            rank_next = size, len(shared)
            if rank_next > rank:
                best, rank = chosen, rank_next
    return best


def choose_raster(before, after, commands, viable, fold, use_terminal=False):
    if viable.sum() < MIN_FIT + MIN_CHECK:
        return None
    if use_terminal:
        pairs = conditional_pairs(before, after, commands, fold)
    else:
        pairs = coordinate_pairs(command_motion(before, after, commands, viable, fold))
    if not pairs:
        return None
    axes_obs, maps = zip(*pairs, strict=True)
    axes = tuple(column for pair in axes_obs for column in pair)
    command_ids = set.intersection(*(set(profiles) for profiles in maps))
    motions = tuple((action, tuple(profiles[action] for profiles in maps)) for action in sorted(command_ids))
    by_action = dict(motions)
    included = np.isin(commands, list(command_ids))
    before = before[included]
    commands, viable, fold = (array[included] for array in (commands, viable, fold))
    positions = before[:, axes].astype(int).reshape(len(before), len(pairs), 2)
    direction = np.asarray([by_action[action] for action in commands])
    targets = positions + direction
    fitting, checking = fold == 0, fold == 2
    if any((selector & label).sum() < MIN_CHECK for selector in (fitting, checking) for label in (viable, ~viable)):
        return None
    minimum_height, minimum_width = np.max(positions[fitting], axis=(0, 1)) + 1
    successful = fitting & viable
    destination = targets[successful]
    eligible = []
    for height in range(max(MIN_SIDE, minimum_height), MAX_SIDE + 1):
        for width in range(max(MIN_SIDE, minimum_width), MAX_SIDE + 1):
            if ((destination < 0) | (destination >= (height, width))).any():
                continue
            size = height * width
            for offset in range(before.shape[1] - size + 1):
                if any(offset <= coord < offset + size for coord in axes):
                    continue
                flat = positions[fitting, :, 0] * width + positions[fitting, :, 1] + offset
                visited = np.take_along_axis(before[fitting], flat, axis=1)
                entered = destination[..., 0] * width + destination[..., 1] + offset
                previous_value = np.take_along_axis(before[successful], entered, axis=1)
                free = tuple(np.unique(np.r_[visited.ravel(), previous_value.ravel()]).tolist())
                if len(free) > 4:
                    continue
                candidate = Raster(axes, (height, width), offset, free, motions)
                legal = candidate.permits(candidate.cells(before[fitting]), targets[fitting]).all(axis=1)
                failures = int((legal & ~viable[fitting]).sum())
                successes = int((legal & viable[fitting]).sum())
                eligible.append(((failures, -successes, -size, offset, height), candidate))
    if not eligible:
        return None
    _, candidate = min(eligible, key=lambda item: item[0])
    predicted = candidate.permits(candidate.cells(before[checking]), targets[checking]).all(axis=1)
    hold = viable[checking]
    if (predicted & ~hold).any() or (predicted & hold).sum() < .80 * hold.sum():
        return None
    return candidate
