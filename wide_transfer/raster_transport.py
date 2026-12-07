"""Guard a learned coverage plan and check whether its action meanings survive."""

from dataclasses import asdict, replace

import numpy as np

from wide_transfer.envelope_learner import DeadlineController
from wide_transfer.learned_readout_memory_development import raw
from wide_transfer.public_readout_development import PublicVector
from wide_transfer.raster_effects import Raster
from wide_transfer.raster_effects_development import Coverage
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
        action = super().action(context, remaining, abort)
        if action != self.fallback:
            self.guards[context, action] = ExpectedMotion(self.raster.axes[:2], self.expected, self.floor)
        return action

    def record(self):
        encoded = None if self.raster is None else asdict(self.raster)
        return dict(raster_coverage=encoded, rows=[], fallback=self.fallback)


def restore(record, interface):
    body = record["deadline"]["raster_coverage"]
    model = None
    if body is not None:
        model = Raster(tuple(body["axes"]), tuple(body["shape"]), int(body["offset"]), tuple(body["free"]),
                       tuple((command, tuple(map(tuple, movements))) for command, movements in body["commands"]))
    return DeadlineController(GuardedCoverage(model, interface))


def identify_commands(layout, observations, following, commands, fold, actions):
    previous = dict(layout.commands)
    if set(previous) != set(actions):
        return (), False
    expected = np.asarray([previous[action] for action in actions])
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
    identified = tuple((action, previous[actions[match.indices[index]]]) for index, action in enumerate(actions)
                       if match.allowed[index].sum() == 1)
    return identified, True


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
    inferred, consistent = identify_commands(layout, before, after, commands, fold, actions)
    if not inferred:
        return None, 0, consistent
    updated = validate_layout(replace(layout, commands=inferred), before, commands, viable, fold)
    return updated, len(inferred), consistent
