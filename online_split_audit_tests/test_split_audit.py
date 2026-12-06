import json
import unittest

from online_event import PhasePlan
from online_repair_tests.test_repair import productive_motif
from online_split_audit import confirm, freeze_case, lower_mean
from online_split_audit_study import score
from online_study.learning import Controller, Representation
from online_study.worlds import make_world


class SplitAuditTests(unittest.TestCase):
    def test_inversion_uses_bounded_reference_samples(self):
        upper = 1 - lower_mean([0.75] * 64, 0.0125)
        self.assertLess(0.30, upper)
        self.assertLess(upper, 0.32)
        self.assertGreater(lower_mean([1.0] * 5, 0.0125), upper)

    def test_confirmation_of_productive_plan_and_abstention_on_fallback(self):
        world = make_world("gated", 128, 11)
        motif = productive_motif(world)
        plan = PhasePlan(motif.fallback, motif, ())
        confirmed = confirm(plan, world, "split-test", 900, split=True)
        fallback = Controller(Representation(), motif.fallback)
        unchanged = confirm(fallback, world, "split-test", 900, split=True)
        self.assertGreater(confirmed["bound"], 0)
        self.assertEqual(unchanged["bound"], 0)
        for result in (confirmed, unchanged):
            self.assertEqual(result["reference_steps"], 128)
            self.assertLessEqual(result["reference_steps"] + result["candidate_steps"], 900)

    def test_freeze_binds_both_audits_to_same_policy(self):
        case = json.loads(json.dumps(freeze_case("gated", 128, 57, "goal_change", smoke=True)))
        paired, split = score(case)
        self.assertEqual(paired["policy_sha"], split["policy_sha"])
        case["arms"]["split"]["reference_steps"] += 1
        with self.assertRaisesRegex(ValueError, "assigned interaction budget"):
            score(case)


if __name__ == "__main__":
    unittest.main()
