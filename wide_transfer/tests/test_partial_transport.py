from types import SimpleNamespace
import unittest

import numpy as np

from wide_transfer.decision_switch_audit import changed_decision
from wide_transfer.envelope_learner import DeadlineController
from wide_transfer.partial_transport_policy import PartialResponse, restore
from wide_transfer.public_readout_development import PublicVector
from wide_transfer.public_response_policy import RecordedResponse


def response(first):
    offsets = [[0.], [1.]] if first else [[1.], [0.]]
    return DeadlineController(RecordedResponse(dict(actions=[0, 1], retained=[], angles=[], history=False,
        scales=[1.], centers=[0.], basis=[[1.]], commands=[[], []], transition=[[0.]], offset=offsets,
        bias=[0.], goal=[0.], cost=[[1.]], effort=[0., 0.]), 255))


class PartialTransportTests(unittest.TestCase):
    def test_count_is_deterministic_on_a_replayed_public_history(self):
        incumbent, updated = response(True), response(False)
        mixed = DeadlineController(PartialResponse(incumbent, updated, 17, 4))
        interface = SimpleNamespace(horizon=17, fallback=255, protected=(0, 1, 255), deployment=(0, 1, 255))
        recovered = restore(mixed.record(), interface)
        observation = PublicVector(123, np.zeros(2))
        # The public vector, not the evaluator's integer label, determines a fixed schedule.
        replay_observation = PublicVector(456, np.zeros(2))
        context = mixed.representation.start(observation)
        replay = recovered.representation.start(replay_observation)
        self.assertEqual(context.slots, replay.slots)
        self.assertEqual(len(context.slots), 4)
        trace = []
        for remaining in range(17, 0, -1):
            command = mixed.action(context, remaining)
            self.assertEqual(command, recovered.action(replay, remaining))
            trace.append((remaining, command, SimpleNamespace(observation=observation)))
            context = mixed.representation.advance(context, command, observation)
            replay = recovered.representation.advance(replay, command, replay_observation)
        trial = SimpleNamespace(observation=observation, trace=trace)
        self.assertEqual(sum(command == 1 for _, command, _ in trace), 4)
        self.assertEqual(trace[-1][1], 255)
        self.assertFalse(changed_decision(trial, mixed))
        self.assertFalse(changed_decision(trial, recovered))
        self.assertTrue(changed_decision(trial, incumbent))

    def test_restoration_checks_available_commands_and_retreat(self):
        incumbent, updated = response(True), response(False)
        mixed = DeadlineController(PartialResponse(incumbent, updated, 17, 8))
        interface = SimpleNamespace(horizon=17, fallback=255, protected=(0, 255), deployment=(0, 1, 255))
        with self.assertRaises(ValueError):
            restore(mixed.record(), interface)
        context = mixed.representation.start(1)
        self.assertEqual(mixed.action(context, 17), 255)
        self.assertEqual(mixed.action(mixed.representation.start(PublicVector(3, np.zeros(2))), 17, True), 255)
