"""Guard a learned coverage plan and check whether its action meanings survive."""

from dataclasses import asdict, replace
from collections import deque
from itertools import product

import numpy as np

from wide_transfer.envelope_learner import DeadlineController
from wide_transfer.learned_readout_memory_development import raw
from wide_transfer.public_readout_development import PublicVector
from wide_transfer.raster_effects import Raster
from wide_transfer.raster_effects_development import Coverage, cover
from wide_transfer.spatial_permutation import perfect_matching


class ExpectedMotion:
    def __init__(self, axes, expected, floor):
        self.axes, self.expected, self.floor = axes, expected, floor

    def __eq__(self, result):
        readout, reward, _ = result
        return (isinstance(readout, PublicVector) and reward != self.floor
                and tuple(raw(readout)[list(self.axes)]) == self.expected)

    def __getitem__(self, _):
        return None


class GuardedCoverage(Coverage):
    def __init__(self, raster, interface):
        super().__init__(raster, interface)
        self.floor = interface.fixed_retreat

    def action(self, context, remaining, abort=False):
        self.guards.clear()
        if abort or self.raster is None:
            return self.fallback
        readout = raw(context[0])
        coordinates = readout[list(self.raster.axes)]
        if not np.equal(coordinates, np.round(coordinates)).all():
            return self.fallback
        positions = self.raster.positions(readout).reshape(-1, 2)
        available = self.raster.cells(readout)
        lead = tuple(positions[0])
        if remaining == self.horizon:
            if not self.raster.permits(available, positions).all():
                return self.fallback
            walk = cover(available.reshape(self.raster.shape), lead)
            self.route = [tuple(point) for point in np.cumsum((lead, *walk), axis=0)[1:]]
            self.expected = lead
        if lead != self.expected:
            return self.fallback
        if self.route and lead == self.route[0]:
            self.route.pop(0)
        if not self.route:
            return self.fallback
        target = self.route[0]
        step = next_motion(self.raster, available, positions, self.commands, target, 1)
        action = None if step is not None else common_move(self.raster, available, positions, target)
        if step is None and action is None:
            step = next_motion(self.raster, available, positions, self.commands, target, min(4, remaining - 1))
        if step is not None:
            index, following = step
            action = self.raster.commands[index][0]
            target = tuple(following[0])
        if action is None:
            return self.fallback
        self.expected = target
        self.guards[context, action] = ExpectedMotion(self.raster.axes[:2], self.expected, self.floor)
        return action

    def record(self):
        encoded = None if self.raster is None else asdict(self.raster)
        return dict(raster_coverage=encoded, rows=[], fallback=self.fallback)


def next_motion(raster, available, positions, motions, target, limit):
    """Use checked joint motions to reach the next waypoint when a direct move is missing."""
    cells = np.broadcast_to(available, (len(motions), available.size))
    frontier = deque([(positions, 0, None)])
    seen = {tuple(positions.ravel())}
    while frontier:
        position, depth, first = frontier.popleft()
        arrivals = position[None, :, :] + motions
        admissible = raster.permits(cells, arrivals).all(axis=1)
        reaches = np.equal(arrivals[:, 0, :], target).all(axis=1)
        matches = np.flatnonzero(admissible & reaches)
        if len(matches):
            index = int(matches[0])
            return first if first is not None else (index, arrivals[index])
        if depth + 1 >= limit:
            continue
        for index in np.flatnonzero(admissible):
            following = arrivals[index]
            key = tuple(following.ravel())
            if key not in seen:
                seen.add(key)
                frontier.append((following, depth + 1, first if first is not None else (int(index), following)))
    return None


def common_move(raster, available, positions, target):
    """Keep a command when all surviving meanings permit the planned progress."""
    for action, meanings in raster.ambiguous:
        arrivals = positions[None, :, :] + np.asarray(meanings)
        if np.equal(arrivals[:, 0], target).all():
            cells = np.broadcast_to(available, (len(meanings), available.size))
            if raster.permits(cells, arrivals).all():
                return action
    return None


def restore(record, interface):
    body = record["deadline"]["raster_coverage"]
    model = None
    if body is not None:
        model = Raster(tuple(body["axes"]), tuple(body["shape"]), int(body["offset"]), tuple(body["free"]),
                       tuple((command, tuple(map(tuple, movements))) for command, movements in body["commands"]),
                       tuple((command, tuple(tuple(map(tuple, motion)) for motion in options))
                             for command, options in body.get("ambiguous", ())))
    return DeadlineController(GuardedCoverage(model, interface))


def command_options(layout, observations, following, commands, fold, actions):
    previous = dict(layout.commands)
    if len(set(previous.values())) != len(previous):
        return (), False
    if set(previous) == set(actions):
        semantics = tuple(previous[action] for action in actions)
    else:
        if not previous or not set(previous) <= set(actions):
            return (), False
        # When the catalogue has the size of the observed product, test the full set of joint effects.
        components = tuple(tuple(sorted(set(items))) for items in zip(*previous.values(), strict=True))
        semantics = tuple(product(*components))
    if len(set(semantics)) != len(actions):
        return (), False
    expected = np.asarray(semantics)
    movement = (following[:, layout.axes] - observations[:, layout.axes]).reshape(len(observations), -1, 2)
    compatible = np.ones((len(actions), len(actions)), dtype=bool)
    for index, action in enumerate(actions):
        for changes in movement[(commands == action) & (fold == 0)]:
            informative = changes.any(axis=1)
            compatible[index] &= np.equal(expected[:, informative], changes[informative]).all(axis=(1, 2))
    match = perfect_matching(compatible)
    if match is None:
        return (), False
    for index, action in enumerate(actions):
        for changes in movement[(commands == action) & (fold == 1)]:
            informative = changes.any(axis=1)
            compatible[index] &= np.equal(expected[:, informative], changes[informative]).all(axis=(1, 2))
    match = perfect_matching(compatible)
    if match is None:
        return (), False
    return tuple((action, tuple(semantics[column] for column in np.flatnonzero(match.allowed[index])))
                 for index, action in enumerate(actions)), True


def identified_commands(options):
    return tuple((action, meanings[0]) for action, meanings in options if len(meanings) == 1)


def identify_commands(layout, observations, following, commands, fold, actions):
    options, consistent = command_options(layout, observations, following, commands, fold, actions)
    return identified_commands(options), consistent


def validate_layout(layout, observations, commands, viable, fold):
    """Check permissions in fresh episodes before retaining geometric evidence."""
    vectors = dict(layout.commands)
    relevant = np.isin(commands, tuple(vectors))
    if not relevant.any():
        return None
    observations = observations[relevant]
    commands, viable, fold = (series[relevant] for series in (commands, viable, fold))
    positions = observations[:, layout.axes].astype(int).reshape(len(observations), -1, 2)
    intended = positions + np.asarray([vectors[action] for action in commands])
    height, width = layout.shape
    source = fold == 0
    reached = source & viable
    evidence = fold == 2
    if reached.sum() < 8 or (evidence & viable).sum() < 4 or (evidence & ~viable).sum() < 4:
        return None
    if ((positions[source] < 0) | (positions[source] >= (height, width))).any():
        return None
    if ((intended[reached] < 0) | (intended[reached] >= (height, width))).any():
        return None
    start_ids = layout.offset + positions[source, :, 0] * width + positions[source, :, 1]
    destination_ids = layout.offset + intended[reached, :, 0] * width + intended[reached, :, 1]
    free = np.r_[np.take_along_axis(observations[source], start_ids, axis=1).ravel(),
                 np.take_along_axis(observations[reached], destination_ids, axis=1).ravel()]
    candidate = replace(layout, free=tuple(np.unique(free).tolist()))
    predicted = candidate.permits(candidate.cells(observations[evidence]), intended[evidence]).all(axis=1)
    if (predicted & ~viable[evidence]).any() or (predicted & viable[evidence]).sum() < .80 * viable[evidence].sum():
        return None
    return candidate


def transport(layout, before, after, commands, viable, fold, actions):
    options, consistent = command_options(layout, before, after, commands, fold, actions)
    inferred = identified_commands(options)
    if not inferred:
        return None, 0, consistent
    ambiguous = tuple((action, meanings) for action, meanings in options if len(meanings) > 1)
    updated = validate_layout(replace(layout, commands=inferred, ambiguous=ambiguous), before, commands, viable, fold)
    return updated, len(inferred), consistent
