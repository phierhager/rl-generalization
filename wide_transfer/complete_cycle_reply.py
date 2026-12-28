"""Verify complete public reply cycles when an episode ends with a partial cycle."""

from contextlib import contextmanager
from unittest.mock import patch

import numpy as np

from wide_transfer import public_joint_reply_development as discovery
from wide_transfer import public_joint_reply_live_service as service


def complete_cycle_period(waves):
    """Require the anchor at every complete cycle and reject unexpected interior anchors."""
    length = waves.shape[1]
    visits = np.flatnonzero(np.all(waves == waves[:, :1], axis=0))
    if len(visits) < 3:
        return None
    period = int(visits[1])
    if period < 4:
        return None
    end = length - length % period
    if end < 3 * period:
        return None
    return period if np.array_equal(visits[visits < end], np.arange(0, end, period)) else None


class Controller(service.Controller):
    def action(self, snapshot, remaining, abort=False):
        state, _ = snapshot
        phase = state[0][0] % self.frame.period
        if phase + remaining < self.frame.period:
            return self.reference.action(state[0][1], remaining, abort)
        return super().action(snapshot, remaining, abort)

    def matches(self, trial):
        words, _ = discovery.path(trial)
        period = self.frame.period
        end = len(words) - len(words) % period
        if not end or any(not self.recognized(age % period, word) for age, word in enumerate(words[:end])):
            return False
        observed = discovery.read_frame(np.asarray([words[:end]]), self.frame)
        return observed is not None and all(tuple(word) not in self.codes for word in observed[0])


@contextmanager
def checked_complete_cycles():
    """Use the same full-policy admission checks on the complete-cycle program."""
    with (patch.object(discovery, 'period_of_anchor', complete_cycle_period),
          patch.object(service, 'Controller', Controller)):
        yield
