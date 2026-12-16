"""Learn command availability without interrupting the incumbent exploration schedule."""

from bisect import bisect_right

from wide_transfer.availability_structure_development import MatchedFields, matched_blocks
from wide_transfer.certified_available_feedback import DISCOVERY_TIMES, AvailableMemoryFit
from wide_transfer.certified_marker_memory import MarkerMemoryFit
from wide_transfer.viability_discovery_development import records


class ResetCheckedFields(MatchedFields):
    def __init__(self, world, actions, seed, inspect):
        super().__init__(world, actions, (), seed)
        self.inspect = inspect
        self.accepted_at = None

    def check(self):
        if self.accepted_at is None and (models := self.inspect(self.spent)):
            self.models = models
            self.accepted_at = self.spent

    def reset(self):
        self.check()
        return super().reset()


class PassiveAvailabilityFit(AvailableMemoryFit):
    def inspect(self, spent):
        due = bisect_right(DISCOVERY_TIMES, spent - self.first_interaction)
        if due <= self.next_measurement:
            return ()
        self.next_measurement = due
        interface = self.state.interface
        evidence = tuple(records(self.trials, interface.fixed_retreat, interface.fallback))
        models, _ = matched_blocks(evidence, self.actions) if evidence else ((), 0)
        return models

    def advance(self, world, limit, effort):
        if not self.actions:
            return MarkerMemoryFit.advance(self, world, limit, effort)
        if self.routed is None:
            self.first_interaction = world.spent
            self.routed = ResetCheckedFields(world, self.actions, self.seed, self.inspect)
        MarkerMemoryFit.advance(self, self.routed, limit, effort)
        self.routed.check()
