import json
import unittest

from online_warm_repair import freeze_case, variations
from online_warm_repair_study import score


class WarmRepairTests(unittest.TestCase):
    def test_interior_edits_preserve_the_final_action(self):
        candidate = (1, 2, 3)
        edits = variations(candidate, (1, 2, 3, 4), timing_first=True)
        self.assertIn((1, 2, 4, 3), edits)
        self.assertIn((2, 1, 3), edits)
        self.assertTrue(all(edit[-1] == candidate[-1] for edit in edits))
        self.assertEqual(len(edits), len(set(edits)))

    def test_scorer_checks_switch_clock_and_paired_initial_evidence(self):
        cases = [json.loads(json.dumps(freeze_case("gated", 64, 71, regime, smoke=True)))
                 for regime in ("stationary", "new_reward")]
        baseline, shifted = cases
        self.assertEqual(baseline["fit_sha"], shifted["fit_sha"])
        self.assertEqual(baseline["initial"], shifted["initial"])
        self.assertEqual(len(score(shifted)), 3)
        shifted["switch_clock"] -= 1
        with self.assertRaisesRegex(ValueError, "registered change point"):
            score(shifted)


if __name__ == "__main__":
    unittest.main()
