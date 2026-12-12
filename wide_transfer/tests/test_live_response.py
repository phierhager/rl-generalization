import unittest

from online_study.learning import Controller, Representation
from wide_transfer.envelope_learner import DeadlineController
from wide_transfer.live_response_learner import LiveTranslation, restore
from wide_transfer.protected_monitor_development import PublicFeatures
from wide_transfer.spatial_goal import SpatialToken
from wide_transfer.transport_learner import empty_proof
from wide_transfer.transport_response_shard_recovery import repair_stage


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

    def test_transport_repair_labels_fit_the_legacy_evaluation_record(self):
        cycle = dict(response_transport=True, selected="unchecked_transport", bank={"incumbent": "prior"},
                     policy="prior", goals=None, states=None, proof=empty_proof("no_checked_transport"))
        supported = dict(cycle, selected="transport_commands", bank={"incumbent": "prior", "transport_commands": "fresh"},
                         policy="fresh", proof=dict(cycle["proof"], bound=.1))

        def value(key):
            score = .5 if key[0] == "prior" else .8
            return dict(rank=score, validation=score)

        unchecked = repair_stage(cycle, value, "actions")
        checked = repair_stage(supported, value, "actions")
        self.assertEqual((unchecked["selected_value"], unchecked["certified"]), (.5, False))
        self.assertEqual((checked["selected_value"], checked["certified"]), (.8, True))
        self.assertEqual((checked["goals"], checked["retained"], checked["forecast"]), (0, 0, None))
        self.assertEqual(cycle["selected"], "unchecked_transport")
        self.assertIsNone(cycle["goals"])


if __name__ == "__main__":
    unittest.main()
