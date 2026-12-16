import unittest

from online_study.worlds import Outcome
from wide_transfer.envelope_learner import EnvelopeInterface
from wide_transfer.evidence_budget import Budget
from wide_transfer.improvement_learner import run


class TwoActions:
    interface = EnvelopeInterface(5, 127, (0, 1, 127), (0, 1, 127), fixed_retreat=0.25,
                                  early_exit_floor=1.0, terminal_rewards_only=True)

    def __init__(self, floor_breaks):
        self.floor_breaks = floor_breaks
        self.spent = self.blocked = 0

    def reset(self):
        self.spent += 1
        self.remaining = 5
        return 0

    def step(self, action):
        self.spent += 1
        self.remaining -= 1
        if action == 127:
            return action, Outcome(9, 0.25, 0, True)
        shifted = self.spent >= 600
        if shifted and self.floor_breaks:
            return action, Outcome(1, 0.0, 0, True)
        solved = action == int(shifted)
        return action, Outcome(2 if solved else 1, float(solved), 0, solved or self.remaining == 0)

    def truncate(self):
        pass


SCHEDULE = Budget(initial=512, fit=256, increment=64, screen=64, repair_fit=128, repair_total=512,
                  renew=256, lease=64, reference_trials=16)


class ImprovementLearnerTests(unittest.TestCase):
    def test_action_change_keeps_released_episodes_above_retreat(self):
        learned = run(TwoActions(False), "improvement-test", 1500, SCHEDULE)
        self.assertIsNotNone(learned["initial"])
        self.assertEqual(learned["spent"], 1500)
        self.assertTrue(all(value >= 0.25 for ticket in learned["tickets"] for value in ticket["returns"]))

    def test_live_breach_records_exposure_and_revokes_release(self):
        learned = run(TwoActions(True), "improvement-test", 1500, SCHEDULE)
        alarm = next(alarm for alarm in learned["alarms"] if alarm["stage"] == "envelope")
        self.assertEqual(alarm["time"], 600)
        self.assertEqual(learned["tickets"][-1]["end"], alarm["time"])
        self.assertEqual(learned["spent"], 1500)
