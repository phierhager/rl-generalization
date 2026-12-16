import json
import unittest
from random import Random

from online_event import exact_evaluation
from online_goal_repair import auditions, freeze_case, suffix_edits
from online_goal_repair_study import score
from online_repair import GoalChangeWorld
from online_repair_tests.test_repair import productive_motif
from online_study.worlds import ProtectedEpisodes, make_world


class GoalRepairTests(unittest.TestCase):
    def test_edits_preserve_the_final_action(self):
        edits = suffix_edits((1, 1, 9), (1, 2))
        self.assertEqual(edits, ((1, 1, 1, 9), (1, 1, 2, 9), (1, 9), (2, 2, 9)))

    def test_changed_route_has_new_guards_and_observed_boundary(self):
        base = make_world("gated", 128, 11)
        original = productive_motif(base)
        changed = GoalChangeWorld(base, 3)
        environment = ProtectedEpisodes(changed, "goal-repair-test")
        revised, evidence = auditions(environment, original, Random(0), 768, edited=True)
        self.assertIsNotNone(revised)
        self.assertEqual(evidence["boundary"], 3)
        self.assertEqual(revised.pooled, original)
        self.assertNotEqual(revised.by_phase[0][1].recipes, original.recipes)
        self.assertAlmostEqual(exact_evaluation(revised, changed)[0], 1.0)
        self.assertTrue(all(t["spent"] == 1 + t["replay_steps"] + len(t["tape"]) for t in evidence["trials"]))

    def test_stationary_replay_ends_within_detection_budget(self):
        base = make_world("gated", 128, 11)
        environment = ProtectedEpisodes(base, "stationary-goal-repair-test")
        revised, evidence = auditions(environment, productive_motif(base), Random(0), 768, edited=True)
        self.assertIsNone(revised)
        self.assertIsNone(evidence["boundary"])
        self.assertLessEqual(evidence["spent"], 256)
        self.assertFalse(any(trial["tape"] for trial in evidence["trials"]))

    def test_frozen_budget_is_checked(self):
        case = json.loads(json.dumps(freeze_case("delayed", 128, 23, "goal_change", smoke=True)))
        self.assertEqual(len(score(case)), 3)
        case["arms"]["random_suffix"]["allowance"] += 1
        with self.assertRaisesRegex(ValueError, "assigned interaction budget"):
            score(case)


if __name__ == "__main__":
    unittest.main()
