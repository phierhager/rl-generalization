import unittest

from online_study.worlds import Outcome
from test_evidence_budget import FIXTURE
from wide_transfer.envelope_learner import EnvelopeInterface, restore, run


class DeadlineWorld:
    interface = EnvelopeInterface(4, 0, (0, 1, 2), (0, 1, 2),
                                  fixed_retreat=0.25, early_exit_floor=1.0, terminal_rewards_only=True)

    def __init__(self):
        self.spent = self.blocked = 0
        self.steps = 0

    def reset(self):
        self.spent += 1
        self.steps = 0
        return 0

    def step(self, action):
        self.spent += 1
        self.steps += 1
        winner = 1 if self.spent < 1100 else 2
        success = action == winner and self.steps >= 2
        done = action == 0 or success or self.steps == self.interface.horizon
        return action, Outcome(0, 0.25 if action == 0 else float(success), 0, done)

    def truncate(self):
        pass


class UnverifiedWorld(DeadlineWorld):
    interface = EnvelopeInterface(4, 0, (0, 1, 2), (0, 1, 2), fixed_retreat=0.25)


class BreachedWorld(DeadlineWorld):
    def step(self, action):
        _, outcome = super().step(action)
        if action == 2:
            return action, Outcome(0, 0.0, 0, True)
        return action, outcome


class EnvelopeLearnerTests(unittest.TestCase):
    def test_deadline_policy_preserves_its_floor_after_a_control_reversal(self):
        result = run(DeadlineWorld(), "outcome-envelope", 2800, FIXTURE)
        self.assertEqual(result["spent"], 2800)
        self.assertIsNotNone(result["initial"])
        self.assertTrue(any(cycle["proof"]["reason"] == "rolling" for cycle in result["cycles"]))
        self.assertTrue(any(alarm["time"] >= 1100 for alarm in result["alarms"]))
        self.assertTrue(all(value >= 0.25 for ticket in result["tickets"] for value in ticket["returns"]))
        policy = restore(result["records"][result["initial"]], 4)
        self.assertEqual(policy.action(policy.representation.start(0), 1), 0)

    def test_missing_envelope_lets_the_learner_explore_and_require_retreat(self):
        result = run(UnverifiedWorld(), "unknown-envelope", 1200, FIXTURE)
        self.assertEqual(result["spent"], 1200)
        self.assertIsNone(result["initial"])
        self.assertFalse(result["tickets"])
        self.assertTrue(all(cycle["proof"]["reason"] == "unverified_envelope" for cycle in result["cycles"]))

    def test_protected_early_loss_invalidates_a_claimed_envelope(self):
        result = run(BreachedWorld(), "wrong-envelope", 1200, FIXTURE)
        self.assertIsNone(result["initial"])
        self.assertFalse(result["tickets"])
        self.assertEqual(result["alarms"][0]["stage"], "envelope")


if __name__ == "__main__":
    unittest.main()
