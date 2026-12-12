from itertools import product
from math import inf, isclose
import unittest

from wide_transfer.pressure_role_frontier import design_roles
from wide_transfer.pressure_scope_confidence import confidence_vertices, expanded_vertices


class PressureRoleTests(unittest.TestCase):
    def test_isolated_modes_condition_on_the_susceptible_strata(self):
        ordinary = (.991, .007, .002)
        plan = design_roles(ordinary, ((0., 1., 0.), (0., 0., 1.)), (0., 1., 1.))
        self.assertAlmostEqual(plan.amplification, 1. / .009)
        self.assertAlmostEqual(plan.protected[1], .007 / .009)
        self.assertAlmostEqual(plan.first_loss_bound(plan.operation_cap(.05)), .05)
        self.assertLessEqual(plan.cumulative_bound(.85, 380), plan.first_loss_bound(.85))

    def test_uncovered_stratum_precludes_positive_assignment(self):
        ordinary = (.991, .007, .002)
        mode = ((0., 1., 0.),)
        uncovered = design_roles(ordinary, mode, (0., 1., 1.))
        self.assertEqual(uncovered.operation_cap(.05), 0.)
        self.assertEqual(uncovered.first_loss_bound(.85), 1.)
        safe = design_roles(ordinary, mode, (0., 0., 0.))
        self.assertEqual(safe.amplification, inf)
        self.assertEqual(safe.cumulative_bound(1., 6, 2), 0.)

    def test_repair_bound_matches_an_adversary_enumerating_extreme_risks(self):
        operation = .88
        ordinary = (.72, .22, .06)
        upper = (0., .70, 1.)
        plan = design_roles(ordinary, ((.3, .5, .2), (.1, .1, .8)), upper)
        risks = []
        for hazards in product(*(tuple({0., cap}) for cap in upper)):
            operating = operation * sum(w*h for w, h in zip(ordinary, hazards, strict=True))
            probing = (1.-operation) * sum(w*h for w, h in zip(plan.protected, hazards, strict=True))
            risks.append((operating, probing))
        values = [0., 0., 0., 0.]
        for time in range(1, 10):
            previous = values
            values = [0.] + [max(operating + probing * previous[k-1] + (1.-operating-probing) * previous[k]
                                 for operating, probing in risks) for k in range(1, 4)]
            for k in range(4):
                self.assertTrue(isclose(plan.cumulative_bound(operation, time, k), values[k], abs_tol=1e-12))

    def test_known_joint_direction_can_support_more_operational_requests(self):
        ordinary = (.991, .002, .007)
        modes = ((0., 1., 0.), (0., 0., 1.))
        upper = (0., 1., 1.)
        plan = design_roles(ordinary, modes, upper, hazard_vertices=((0., 1., .05),))
        broad = design_roles(ordinary, modes, upper)
        self.assertEqual(plan.modes, (1., 0.))
        self.assertGreater(plan.operation_cap(.05), broad.operation_cap(.05))
        operational = .95 * (.002 + .007 * .05)
        protected = .05
        expected = operational/(operational+protected) * (1.-(1.-operational-protected)**60)
        self.assertAlmostEqual(plan.cumulative_bound(.95, 60), expected)

    def test_calibration_keeps_positive_mass_for_an_unobserved_direction(self):
        safe, failure = (0., 0.), (0., 1.)
        observed = [safe] * 100
        missing, upper, vertices = confidence_vertices((safe,), (safe, failure), observed, .05)
        self.assertEqual(missing, 0)
        self.assertAlmostEqual(upper, 1.-.05**.01)
        self.assertEqual(vertices, (safe, (0., upper)))
        self.assertEqual(expanded_vertices((safe,), (safe, failure), 1.), (safe, failure))


if __name__ == '__main__':
    unittest.main()
