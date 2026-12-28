"""Match the original inspection schedule with the availability model disabled."""

from wide_transfer.availability_structure_development import matched_blocks
from wide_transfer.certified_available_feedback import DISCOVERY_TIMES, AvailableMemoryFit
from wide_transfer.certified_marker_memory import MarkerMemoryFit
from wide_transfer.viability_discovery_development import records


class AvailabilityTimingControl(AvailableMemoryFit):
    def __init__(self, interface, seed, baseline, previous, archives):
        super().__init__(interface, seed, baseline, previous, archives)
        self.accepted_at = None

    def advance(self, world, limit, effort):
        start = world.spent
        if self.first_interaction is None:
            self.first_interaction = start
        while self.accepted_at is None and self.next_measurement < len(DISCOVERY_TIMES) and world.spent < limit:
            boundary = self.first_interaction + DISCOVERY_TIMES[self.next_measurement]
            if world.spent < boundary:
                MarkerMemoryFit.advance(self, world, min(boundary, limit), max(0, effort - (world.spent - start)))
            if world.spent < boundary:
                break
            self.next_measurement += 1
            interface = world.interface
            evidence = tuple(records(self.trials, interface.fixed_retreat, interface.fallback))
            models, _ = matched_blocks(evidence, self.actions) if self.actions and evidence else ((), 0)
            if models:
                self.accepted_at = world.spent
        if world.spent < limit:
            MarkerMemoryFit.advance(self, world, limit, max(0, effort - (world.spent - start)))
