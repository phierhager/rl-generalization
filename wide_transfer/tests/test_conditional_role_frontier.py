import unittest

from wide_transfer.conditional_role_frontier import duty_limit, endpoint, loss_probabilities


class ConditionalRoleFrontierTest(unittest.TestCase):
    def test_bounds_one_mean_over_two_unknown_category_masses(self):
        expected = (0., .02, .0396, .9, .902, .99)
        for actual, target in zip(loss_probabilities(.02, .9), expected, strict=True):
            self.assertAlmostEqual(actual, target)
        self.assertAlmostEqual(endpoint((0., .1, 1.), (.1, .2, .2), (.5, .7, .45), maximize=True), .495)
        self.assertAlmostEqual(endpoint((0., .1, 1.), (.1, .2, .2), (.5, .7, .45), maximize=False), .23)

    def test_recovers_the_exact_high_duty_limit_for_known_frequencies(self):
        masses = (.5, .4, 0., .1, 0., 0.)
        both = masses, masses
        self.assertAlmostEqual(duty_limit(.025, both, True), .4)
        self.assertAlmostEqual(duty_limit(.025, both, False), .4)
