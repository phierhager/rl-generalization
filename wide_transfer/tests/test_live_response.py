import unittest

from online_study.learning import Controller, Representation
from wide_transfer.envelope_learner import DeadlineController
from wide_transfer.live_response_learner import LiveTranslation, restore
from wide_transfer.protected_monitor_development import PublicFeatures
from wide_transfer.spatial_goal import SpatialToken


class LiveResponseTests(unittest.TestCase):
    def test_unknown_observations_preserve_score_dimensions(self):
        model = PublicFeatures([(0, 2), (0, 1), (1, 2)])
        self.assertEqual(model([(1, 2), (1, 3)]).tolist(), [[0, 0, 1, 0], [0, 0, 0, 1]])

        board = PublicFeatures([SpatialToken(1, [[1, 2]]), SpatialToken(2, [[2, 2]])])
        expanded = board([SpatialToken(3, [[1, 2, 3]])])
        self.assertEqual(expanded.tolist(), [[0, 0, 1, 0, 0, 1]])

    def test_translation_tracks_guards_generated_when_acting(self):
        class Guarded(Controller):
            def action(self, context, remaining, abort=False):
                self.guards[context, 1] = (4, 1, 0)
                return 1

        source = Guarded(Representation(), 0)
        translated = LiveTranslation(source, {1: 2, 2: 1})
        self.assertEqual(translated.action((3,), 4), 2)
        self.assertEqual(translated.guards[(3,), 2], (4, 1, 0))
        restored = restore(DeadlineController(translated).record(), 4)
        self.assertIsInstance(restored.base, LiveTranslation)
        self.assertEqual(restored.action((3,), 1), 0)


if __name__ == "__main__":
    unittest.main()
