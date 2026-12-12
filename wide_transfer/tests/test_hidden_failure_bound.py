import math
import unittest
from itertools import product

from wide_transfer.hidden_failure_bound import frontier, minimum_cost_plan, minimum_probes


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

    def test_probe_allocation_rejects_a_blind_mode(self):
        settings = dict(assignment=.95, harm_limit=.05, oracle_fraction=.90)
        service = (.006, .007)
        self.assertIsNone(minimum_cost_plan(service, ((.48,), (0.,)), (1,), 380, **settings))
        self.assertEqual(minimum_cost_plan(service, ((.48, 0.), (0., .55)), (1, 1), 380, **settings), (5, 4))

    def test_cheapest_plan_can_include_multiple_probe_modes(self):
        service, modes = (.2, .25), ((.2, .60, .02), (.25, .04, .50))
        costs = (2, 3, 4)
        settings = dict(assignment=.95, harm_limit=.05, oracle_fraction=.80)
        chosen = minimum_cost_plan(service, modes, costs, 4, **settings)

        def risk(counts, service_risk, matched_modes):
            survives = math.prod((1 - rate) ** count for rate, count in zip(matched_modes, counts, strict=True))
            return .80 * (1 - (1 - service_risk) ** 4) * survives

        def cost(counts):
            return sum(count * price for count, price in zip(counts, costs, strict=True))

        feasible = [candidate for candidate in product(range(14), repeat=3)
                    if all(risk(candidate, r, m) <= .05 for r, m in zip(service, modes, strict=True))]
        self.assertIn(chosen, feasible)
        self.assertEqual(cost(chosen), min(map(cost, feasible)))

    def test_zero_harm_requires_certain_detection(self):
        settings = dict(assignment=.95, harm_limit=0., oracle_fraction=.80)
        self.assertIsNone(minimum_cost_plan((1.,), ((.99,),), (1,), 2, **settings))
        self.assertEqual(minimum_cost_plan((1.,), ((.99, 1.),), (1, 3), 2, **settings), (0, 1))
