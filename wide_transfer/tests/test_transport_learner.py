import json
import unittest

from online_study.worlds import Outcome
from wide_transfer.envelope_learner import DeadlineController, EnvelopeInterface
from wide_transfer.transport_learner import CheckedTrials, EnvelopeBreach, Translated, restore, used_actions
from wide_transfer.typed_portfolio import Feedback


class BreachedTrial:
    interface = EnvelopeInterface(4, 127, (0, 127), (0, 127), fixed_retreat=0.25,
                                  early_exit_floor=1.0, terminal_rewards_only=True)

    def reset(self):
        self.truncated = False
        return 0

    def step(self, action):
        return action, Outcome(2, 0.0, 0, True)

    def truncate(self):
        self.truncated = True


class TransportLearnerTests(unittest.TestCase):
    def test_round_trip_preserves_translation_and_retreat(self):
        policy = DeadlineController(Translated(Feedback(0, 1, 2, 127), {1: 3, 2: 4}))
        record = json.loads(json.dumps(policy.record()))
        restored = restore(record, 4)
        self.assertEqual(used_actions(record), {3, 4})
        self.assertEqual(restored.action((0,), 4), 3)
        self.assertEqual(restored.action((1,), 4), 4)
        self.assertEqual(restored.action((1,), 1), 127)

    def test_protected_probe_stops_at_observed_early_loss(self):
        world = BreachedTrial()
        trial = CheckedTrials(world)
        trial.reset()
        with self.assertRaises(EnvelopeBreach):
            trial.step(0)
        self.assertTrue(world.truncated)
