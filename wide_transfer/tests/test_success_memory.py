import json
import unittest

import numpy as np

from wide_transfer.certified_marker_memory import MarkerMemory, restore as restore_marker
from wide_transfer.certified_success_memory import SuccessMemory, restore
from wide_transfer.envelope_learner import DeadlineController
from wide_transfer.live_response_learner import LiveTranslation
from wide_transfer.public_readout_development import PublicVector
from wide_transfer.spatial_goal import SpatialToken
from wide_transfer.spatial_search import view


class SuccessMemoryTests(unittest.TestCase):
    def compare_restored(self, observations):
        samples = [(observation, observations[(index - 1) % len(observations)], index % 3, index // 2)
                   for index, observation in enumerate(observations)]
        original = DeadlineController(LiveTranslation(SuccessMemory(samples, 127, history=True), {0: 2, 2: 0}))
        result = restore(json.loads(json.dumps(original.record())), 8)
        for index, observation in enumerate(observations):
            state = observation, observations[(index - 1) % len(observations)]
            self.assertEqual(original.action(state, 8), result.action(state, 8))
            self.assertEqual(result.action(state, 1), 127)

    def test_numeric_feedback_round_trips(self):
        self.compare_restored([PublicVector(i, np.asarray([float(i), float(i % 2)])) for i in range(12)])

    def test_spatial_feedback_round_trips(self):
        self.compare_restored([SpatialToken(i, [[i % 3, i // 3]]) for i in range(12)])

    def test_marker_policy_keeps_its_position_readout_after_repair(self):
        observations = [SpatialToken(i, [[8, 0]] if i % 2 else [[0, 8]]) for i in range(12)]
        labels = (int(view(observations[0])[0, 1]),)
        samples = [(token, observations[(i - 1) % len(observations)], i % 2, i // 2) for i, token in enumerate(observations)]
        original = DeadlineController(LiveTranslation(MarkerMemory(samples, 127, labels, motion=False), {0: 1, 1: 0}))
        recovered = restore_marker(json.loads(json.dumps(original.record())), 8)
        for i, token in enumerate(observations):
            context = token, observations[(i - 1) % len(observations)]
            self.assertEqual(recovered.action(context, 8), original.action(context, 8))
            self.assertEqual(recovered.action(context, 1), 127)


if __name__ == "__main__":
    unittest.main()
