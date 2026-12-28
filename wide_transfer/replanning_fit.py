"""Audit supported replanning behavior while monitoring changes in response frequency."""

from dataclasses import dataclass

from wide_transfer.envelope_learner import DeadlineController
from wide_transfer.inverse_fit import InverseFit, InverseSpatial, invert, restore as restore_inverse
from wide_transfer.inverse_spatial_search import InverseSearch
from wide_transfer.spatial_controller import SpatialController
from wide_transfer.stochastic_controller import ResponsePolicy
from wide_transfer.transport_learner import Translated


MAX_REPLANS = 8


@dataclass(frozen=True, eq=False)
class CheckedGoal:
    prediction: tuple

    def __eq__(self, outcome):
        board, gain, _ = self.prediction
        observation, reward, _ = outcome
        return board != observation or gain == reward

    def __getitem__(self, column):
        return self.prediction[column]


class ReplanningSpatial(ResponsePolicy):
    """Give the existing response monitor the residuals of a bounded local replanner."""

    def action(self, context, remaining, abort=False):
        if remaining == self.horizon:
            self.expected, self.replanned, self.stopped = None, 0, False
        if self.expected is not None and self.expected[0] != context[0]:
            self.route = ()
            self.replanned += 1
            self.stopped = self.replanned > MAX_REPLANS
        action = SpatialController.action(self, context, remaining, abort or self.stopped)
        self.expected = self.guards.pop((context, action), None)
        if self.expected is not None and self.expected[1].required:
            self.guards[context, action] = CheckedGoal(self.expected)
        return action

    def record(self):
        return dict(SpatialController.record(self), local_replan=True,
                    inverse_search=isinstance(self.search, InverseSearch))


def replanner(policy):
    if type(policy) not in (SpatialController, InverseSpatial):
        return None
    return ReplanningSpatial(policy.search, policy.horizon, policy.fallback, policy.floor, policy.check_goal)


def uses_replanning(record):
    while record:
        if record.get("local_replan"):
            return True
        record = record.get("deadline") or record.get("transport")
    return False


def restore(record, horizon):
    if not uses_replanning(record):
        return restore_inverse(record, horizon)
    if "deadline" in record:
        return DeadlineController(restore(record["deadline"], horizon))
    if "transport" in record:
        return Translated(restore(record["transport"], horizon), dict(record["mapping"]))
    proposal = replanner(restore_inverse(record, horizon))
    if proposal is None:
        raise ValueError("replanning record has no checked categorical effects")
    return proposal


class ReplanningFit(InverseFit):
    def __init__(self, interface, seed, baseline, previous, archives):
        super().__init__(interface, seed, baseline, previous, archives)
        self.replan_source = None
        self.replan_candidates = {}

    def calibrate(self, world, limit):
        stored = self.archives.get(self.shape)
        self.replan_source = stored.policy if stored is not None else None
        super().calibrate(world, limit)

    def bank(self):
        choices = super().bank()
        current = choices.get("inverse_spatial") or choices.get("spatial")
        for name, source in (("replan_spatial", current), ("replan_archived", self.replan_source)):
            previous, proposal = self.replan_candidates.get(name, (None, None))
            if source is not previous:
                nominal = invert(source) or source
                proposal = replanner(nominal)
                self.replan_candidates[name] = source, proposal
            if proposal is not None:
                choices[name] = proposal
        return choices
