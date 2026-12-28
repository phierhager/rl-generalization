import unittest

from online_repair_tests.test_repair import productive_motif
from online_study.worlds import ProtectedEpisodes, make_world
from online_warm_adaptive import adaptive_repair
from online_warm_repair import renewal


class AdaptiveRepairTests(unittest.TestCase):
    def test_terminal_failure_keeps_the_direct_repair(self):
        base = make_world("gated", 128, 11)
        motif = productive_motif(base)
        world = base.target("new_reward")
        baseline, direct = renewal(ProtectedEpisodes(world, "adaptive-test"), motif, 224, "repair")
        chosen, evidence = adaptive_repair(ProtectedEpisodes(world, "adaptive-test"), motif, 224)
        self.assertEqual(evidence["decision"], "timing")
        self.assertEqual(chosen, baseline)
        self.assertEqual(evidence["spent"], direct["spent"])

    def test_intermediate_failure_enables_coverage_search(self):
        base = make_world("gated", 128, 11)
        chosen, evidence = adaptive_repair(ProtectedEpisodes(base.target("drift"), "adaptive-test"),
                                           productive_motif(base), 224)
        self.assertEqual(evidence["decision"], "coverage")
        self.assertIsNotNone(chosen)
        self.assertLessEqual(evidence["spent"], 224)


if __name__ == "__main__":
    unittest.main()
