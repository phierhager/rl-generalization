"""Spend a protected archive preview on complete windows at its checked lag."""

from functools import partial
from unittest.mock import patch

from wide_transfer import clock_context_motion as coded
from wide_transfer import clock_context_motion_service as service
from wide_transfer import delayed_motion_live_service as live
from wide_transfer import delayed_motion_witness as delayed


BASE_RUN = live.run


class ArchiveWindows(delayed.Window):
    def __init__(self, commands, seed, fallback, roles, lag):
        super().__init__(commands, seed, fallback)
        if not 1 <= lag < roles.period:
            raise ValueError('an archive window requires at least one transition within a context')
        self.roles, self.lag = roles, lag

    def start(self, observation):
        age = super().start(observation)
        self.finish = 0
        self.continuation = self.continuations.choice(self.commands)
        return age

    def action(self, age, remaining, abort=False):
        if abort:
            return self.fallback
        phase = (age + self.roles.offset) % self.roles.period
        if age >= self.finish and remaining > self.lag and phase + self.lag < self.roles.period:
            self.finish = age + self.lag
            first = self.treatments.choice(self.commands)
            self.continuation = self.continuations.choice(self.commands)
            self.records[-1][age] = first, self.continuation
            return first
        return self.continuation


def examine(trials, reference, commands, seed, specification):
    """Supply new action contrasts to the original archive forecast and release checks."""
    roles, lag = coded.Roles(*specification[0]), specification[-1]
    scout = ArchiveWindows(commands, f'{seed}:packed-delayed-retention', reference.fallback, roles, lag)
    records = trials.gather(coded.DeadlineController(scout), service.PREVIEW, 'public_clock_role_preview')
    sample = service.measurements(records) if len(records) == service.PREVIEW else None
    if sample is None or coded.roles(sample[0]) != roles:
        return None
    return (*sample, (scout.records, seed))


def run(*args, clock_archive, reuse, **kwargs):
    base_fit = service.fit

    def fit(self, world, reference, capability, deadline, seed, floor, score):
        archive = getattr(self, 'clock_policy_archive', None) if reuse else None
        if archive:
            _, specification, _ = archive[0][0][0]
            if len(specification) == 8:
                preview = partial(examine, specification=specification)
                with patch.object(service, 'examine', preview):
                    return base_fit(self, world, reference, capability, deadline, seed, floor, score)
        return base_fit(self, world, reference, capability, deadline, seed, floor, score)

    with patch.object(service, 'fit', fit):
        return BASE_RUN(*args, clock_archive=clock_archive, reuse=reuse, **kwargs)
