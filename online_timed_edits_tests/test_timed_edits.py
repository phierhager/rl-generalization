import json
import unittest

from online_event import exact_evaluation
from online_repair import GoalChangeWorld
from online_repair_tests.test_repair import productive_motif
from online_study.worlds import ProtectedEpisodes, make_world
from online_timed_edits import freeze_case, timed_auditions
from online_timed_edits_study import score


class TimedEditsTests(unittest.TestCase):
    def test_terminal_failure_prioritizes_length_edits(self):
        original = make_world("gated", 128, 11)
        world = GoalChangeWorld(original, 3)
        environment = ProtectedEpisodes(world, "terminal-edit-test")
        repaired, evidence = timed_auditions(environment, productive_motif(original), 700, local_first=False)
        self.assertEqual(evidence["boundary"], 3)
        self.assertTrue(evidence["timing_first"])
        self.assertIsNotNone(repaired)
        self.assertAlmostEqual(exact_evaluation(repaired, world)[0], 1.0)

    def test_frozen_budget_is_checked(self):
        case = json.loads(json.dumps(freeze_case("gated", 128, 81, "goal_change", smoke=True)))
        self.assertEqual(len(score(case)), 3)
        case["arms"]["timed"]["allowance"] += 1
        with self.assertRaisesRegex(ValueError, "assigned interaction budget"):
            score(case)


if __name__ == "__main__":
    unittest.main()
