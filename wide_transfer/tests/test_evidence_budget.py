import unittest

from online_study.worlds import Outcome
from test_core import Handedness
from wide_transfer.evidence_budget import Budget, run


FIXTURE = Budget(initial=640, fit=128, increment=64, screen=96, repair_fit=128,
                 repair_total=480, renew=400, lease=512)


class NoGain(Handedness):
    def step(self, action):
        self.spent += 1
        return action, Outcome(0, 0.25 if action == 0 else 0.0, 0, True)


class EvidenceBudgetTests(unittest.TestCase):
    def test_exact_fallback_proposals_leave_the_budget_for_exploration(self):
        result = run(NoGain(), "unproductive", 1200, FIXTURE)
        self.assertEqual(result["spent"], 1200)
        self.assertFalse(result["tickets"])
        self.assertTrue(result["cycles"])
        self.assertTrue(all(cycle["proof"]["reason"] == "no_candidate" for cycle in result["cycles"]))
        self.assertGreater(result["cycles"][1]["observed_episodes"], result["cycles"][0]["observed_episodes"])

    def test_a_replacement_gets_a_fresh_audit_after_a_guard_revokes(self):
        result = run(Handedness(), "contract-fixture", 2800, FIXTURE)
        self.assertEqual(result["spent"], 2800)
        self.assertIsNotNone(result["initial"])
        alarm = next(alarm for alarm in result["alarms"] if alarm["time"] >= 995)
        repaired = next(cycle for cycle in result["cycles"]
                        if cycle["start"] >= alarm["time"] and cycle["proof"]["bound"] > 0)
        self.assertNotEqual(repaired["policy"], result["initial"])
        self.assertTrue(repaired["proof"]["reference"])
        self.assertTrue(repaired["proof"]["returns"])


if __name__ == "__main__":
    unittest.main()
