"""Persist checked action constraints and check them during feedback control."""

from dataclasses import dataclass

import numpy as np

from wide_transfer.availability_composition_development import EligibleFeedback
from wide_transfer.availability_structure_development import MatchedFields, matched_blocks
from wide_transfer.certified_marker_memory import MarkerMemoryFit, restore as restore_memory
from wide_transfer.envelope_learner import DeadlineController
from wide_transfer.evidence_budget import BUDGET
from wide_transfer.live_response_learner import LiveTranslation
from wide_transfer.protected_monitor_development import actions_to_probe
from wide_transfer.spatial_permutation import Permutation
from wide_transfer.transport_learner import Translated
from wide_transfer.viability_discovery_development import records


DISCOVERY_TIMES = (BUDGET.fit // 2, BUDGET.fit)
PROPOSAL = "available_feedback"


@dataclass(frozen=True, eq=False)
class Continued:
    floor: float

    def __eq__(self, outcome):
        if not isinstance(outcome, tuple) or len(outcome) != 3:
            return NotImplemented
        return outcome[1] != self.floor

    def __getitem__(self, _):
        # This guard makes no prediction about the public successor or action cost.
        return None


class AvailableMemory(EligibleFeedback):
    def __init__(self, actions, fallback, models, memory, seed, floor):
        super().__init__(actions, fallback, models, memory, seed)
        self.floor = floor
        self.expected = Continued(floor)

    def action(self, context, remaining, abort=False):
        self.guards.clear()
        action = super().action(context, remaining, abort)
        if action != self.fallback:
            self.guards[context, action] = self.expected
        return action

    def contradiction(self, context, action, outcome):
        return action != self.fallback and outcome.done and outcome.reward == self.floor

    def record(self):
        blocks = [dict(start=block.start, stop=block.stop, indices=match.indices.tolist(), allowed=match.allowed.tolist())
                  for block, match in self.models]
        data = dict(actions=self.actions.tolist(), blocks=blocks, memory=self.memory.record(), seed=self.seed, floor=self.floor)
        return dict(available_feedback=data, rows=[], fallback=self.fallback)

    @classmethod
    def from_record(cls, record, horizon):
        data = record["available_feedback"]
        blocks = tuple((slice(block["start"], block["stop"]),
                        Permutation(np.asarray(block["indices"], dtype=int), np.asarray(block["allowed"], dtype=bool)))
                       for block in data["blocks"])
        return cls(data["actions"], record["fallback"], blocks, restore_memory(data["memory"], horizon), data["seed"], data["floor"])


def restore(record, horizon):
    if "deadline" in record:
        return DeadlineController(restore(record["deadline"], horizon))
    if "transport" in record:
        translation = LiveTranslation if record.get("live_guard_transport") else Translated
        return translation(restore(record["transport"], horizon), dict(record["mapping"]))
    if "available_feedback" in record:
        return AvailableMemory.from_record(record, horizon)
    return restore_memory(record, horizon)


def uses_availability(record):
    while record:
        if "available_feedback" in record:
            return True
        record = record.get("deadline") or record.get("transport")
    return False


class AvailableMemoryFit(MarkerMemoryFit):
    def __init__(self, interface, seed, baseline, previous, archives):
        super().__init__(interface, seed, baseline, previous, archives)
        self.first_interaction = None
        self.next_measurement = 0
        self.routed = None
        self.actions = actions_to_probe(interface)

    def advance(self, world, limit, effort):
        start = world.spent
        if self.first_interaction is None:
            self.first_interaction = start
        while self.routed is None and self.next_measurement < len(DISCOVERY_TIMES) and world.spent < limit:
            boundary = self.first_interaction + DISCOVERY_TIMES[self.next_measurement]
            if world.spent < boundary:
                super().advance(world, min(boundary, limit), max(0, effort - (world.spent - start)))
            if world.spent < boundary:
                break
            self.next_measurement += 1
            floor, fallback = world.interface.fixed_retreat, world.interface.fallback
            evidence = tuple(records(self.trials, floor, fallback))
            models, _ = matched_blocks(evidence, self.actions) if evidence else ((), 0)
            if models:
                self.routed = MatchedFields(world, self.actions, models, self.seed)
        if world.spent < limit:
            routed = self.routed if self.routed is not None and self.routed.models else world
            super().advance(routed, limit, max(0, effort - (world.spent - start)))

    def bank(self):
        bank = super().bank()
        if self.routed is None or not self.routed.models:
            return bank
        source = "marker_feedback" if "marker_feedback" in bank else "success_memory"
        memory = bank.get(source)
        if memory is None:
            return bank
        interface = self.state.interface
        constrained = AvailableMemory(self.actions, interface.fallback, self.routed.models, memory, self.seed,
                                     interface.fixed_retreat)
        return {(PROPOSAL if name == source else name): constrained if name == source else policy
                for name, policy in bank.items()}
