import unittest
from dataclasses import replace

import numpy as np

from confirmatory.benchmarks import branch_parameters, continuous_parameters, controlled
from confirmatory.identified import (bernoulli_sequence_interval, branch_parameter_set, branching_routes,
                                    continuous_parameters_from_log, native_bounds, native_candidates, policy_table)
from confirmatory.learner import bernoulli_interval, fit_offline
from confirmatory.structure_study import rollout


class IdentifiedPlannerTests(unittest.TestCase):
    def test_likelihood_intervals_cover_edges_and_improve_resolution(self):
        self.assertEqual(bernoulli_sequence_interval(0, 0), (0.0, 1.0))
        self.assertEqual(bernoulli_sequence_interval(20, 20)[1], 1.0)
        self.assertEqual(bernoulli_sequence_interval(0, 20)[0], 0.0)
        low, high = bernoulli_sequence_interval(490, 500)
        self.assertLess(low, 0.98)
        self.assertGreater(high, 0.98)
        self.assertGreater(low, bernoulli_interval(490, 500, 4096)[0])

    def test_structural_route_retains_key_and_certified_terminal_gain(self):
        seed = 81000
        log = controlled("branching", seed, 0.0, 0.5).log
        lower, upper = branch_parameter_set(log)
        truth = branch_parameters(seed, "within")
        self.assertTrue(np.all(lower <= truth + 1e-12))
        self.assertTrue(np.all(upper >= truth - 1e-12))
        route = max(branching_routes(lower, 32, 24), key=lambda plan: plan.lower_mass)
        lane = sum(-1 if action == 1 else 1 for action in route.actions) % 4
        self.assertEqual(lane, 3)
        true_gain = float(np.prod([truth[action - 1] for action in route.actions])) - 0.4
        self.assertGreaterEqual(true_gain + 1e-12, route.lower_gain)

    def test_native_interval_bounds_cover_the_frozen_policy(self):
        seed = 81000
        data = controlled("continuous", seed, 0.0, 0.5)
        parameters = continuous_parameters_from_log(data.log)
        truth = (*continuous_parameters(seed, "within"), 0.5, 0.05)
        self.assertIsNotNone(parameters)
        for value, radius, actual in zip(parameters.values, parameters.radii, truth, strict=True):
            self.assertLessEqual(abs(value - actual), radius)
        fit = fit_offline("continuous", data, seed)
        _, reference_upper, _ = native_bounds(parameters, fit.encoding, fit.behavior, 32)
        plans = native_candidates(parameters, fit, 32, 32, reference_upper)
        self.assertTrue(plans)
        reference, _ = rollout({}, None, fit.encoding, fit.behavior, truth, 32)
        for plan in plans:
            score, mass = rollout(plan, policy_table(plan, 32), fit.encoding, fit.behavior, truth, 32)
            self.assertGreaterEqual(score - reference + 1e-12, plan["lower_gain"])
            self.assertGreaterEqual(mass + 1e-12, plan["lower_mass"])

    def test_rank_deficiency_prevents_actuator_identification(self):
        log = controlled("continuous", 81000, 0.0, 0.5, 256).log
        self.assertIsNone(continuous_parameters_from_log(replace(log, actions=np.zeros(len(log.actions)))))


if __name__ == "__main__":
    unittest.main()
