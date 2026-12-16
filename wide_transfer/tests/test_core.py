import unittest

import numpy as np

from online_study.worlds import Interface, Outcome
from wide_transfer.core import Schedule, run
from wide_transfer.encoding import category, mesh, numeric


class Handedness:
    interface = Interface(4, 0, (0, 1, 2), (0, 1, 2))

    def __init__(self):
        self.spent = 0
        self.blocked = 0

    def reset(self):
        self.spent += 1
        return 0

    def step(self, action):
        self.spent += 1
        winner = 1 if self.spent < 995 else 2
        reward = 0.25 if action == 0 else float(action == winner)
        return action, Outcome(0, reward, 0, True)

    def truncate(self):
        pass


class FrozenCoreTests(unittest.TestCase):
    def test_mid_lease_change_is_detected_and_recertified(self):
        schedule = Schedule(initial=640, fit=128, screen=96, repair_fit=128,
                            repair_screen=96, repair_total=480, renew=400, lease=512)
        result = run(Handedness(), "contract-fixture", 2800, schedule)
        self.assertIsNotNone(result["initial"])
        self.assertEqual(result["spent"], 2800)
        alarm = next(alarm for alarm in result["alarms"] if alarm["time"] >= 995)
        self.assertLess(alarm["time"] - 995, 128)
        repaired = [ticket for ticket in result["tickets"] if ticket["start"] > alarm["time"]]
        self.assertTrue(repaired)
        self.assertTrue(any(ticket["returns"] and min(ticket["returns"]) == 1 for ticket in repaired))

    def test_encoder_keeps_categories_and_bounded_controls(self):
        self.assertEqual(category(np.array([1, 2])), category([1, 2]))
        self.assertNotEqual(numeric([-0.8], [-1], [1]), numeric([0.8], [-1], [1]))
        controls = mesh(np.array([-2.0]), np.array([3.0]))
        self.assertEqual(min(value[0] for value in controls), -2.0)
        self.assertEqual(max(value[0] for value in controls), 3.0)


if __name__ == "__main__":
    unittest.main()
