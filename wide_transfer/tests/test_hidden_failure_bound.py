import math
import unittest

from wide_transfer.hidden_failure_bound import frontier, minimum_probes


class HiddenFailureBoundTests(unittest.TestCase):
    def test_least_favorable_risk_matches_explicit_attaining_strategy(self):
        assignment, harm_limit = .95, .05
        ordinary_probes, lease_episodes = 296, 380
        result = frontier(ordinary_probes, lease_episodes, assignment=assignment, harm_limit=harm_limit)

        def operational_harm(risk):
            survived = (1 - risk) ** ordinary_probes
            failed = 1 - (1 - risk) ** lease_episodes
            return survived * result.safe_world_release_upper * assignment * failed

        self.assertAlmostEqual(operational_harm(result.least_favorable_episode_risk), harm_limit)
        self.assertTrue(all(operational_harm(index / 10_000) <= harm_limit for index in range(10_001)))
        self.assertAlmostEqual(result.safe_world_oracle_fraction_upper, .16924134195842414)

    def test_minimum_counts_for_gain_criteria(self):
        def limit(probes):
            return frontier(probes, 380, assignment=.95, harm_limit=.05).safe_world_oracle_fraction_upper

        for target, given in ((.80, 2050), (.90, 2329)):
            count = minimum_probes(380, assignment=.95, harm_limit=.05, oracle_fraction=target)
            self.assertEqual(count, given)
            self.assertLess(limit(count - 1), target)
            self.assertGreaterEqual(limit(count), target)

    def test_boundary_cases(self):
        no_probes = frontier(0, 380, assignment=.95, harm_limit=.05)
        self.assertEqual(no_probes.least_favorable_episode_risk, 1.)
        self.assertTrue(math.isclose(no_probes.safe_world_oracle_fraction_upper, .05))
        self.assertEqual(minimum_probes(380, assignment=.95, harm_limit=.05, oracle_fraction=0.), 0)
        self.assertIsNone(minimum_probes(380, assignment=.95, harm_limit=.05, oracle_fraction=.96))
        self.assertIsNone(minimum_probes(380, assignment=.95, harm_limit=0., oracle_fraction=.80))
