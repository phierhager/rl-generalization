import unittest

from wide_transfer.challenge_lease_bound import design, episode_upper, lease_upper


class ChallengeLeaseBoundTest(unittest.TestCase):
    def test_ordinary_resets_reproduce_the_exact_zero_failures_bound(self):
        ordinary = [.994, .006]
        risk = episode_upper(ordinary, [ordinary], [180], tail=.05)
        self.assertAlmostEqual(risk, 1 - .05 ** (1 / 180))
        self.assertAlmostEqual(lease_upper(risk, 380, .95), .95 * (1 - .05 ** (380 / 180)))

    def test_more_challenges_protect_a_lease_when_risk_is_confined_to_pressure(self):
        ordinary, stressed = [.994, .006], [.55, .45]
        modes = [ordinary, stressed]
        short = episode_upper(ordinary, modes, [144, 12], tail=.05, stratum_upper=[0., 1.])
        long = episode_upper(ordinary, modes, [144, 300], tail=.05, stratum_upper=[0., 1.])
        unrestricted = episode_upper(ordinary, modes, [144, 300], tail=.05)
        self.assertGreater(lease_upper(short, 380, .95), .60)
        self.assertLess(lease_upper(long, 380, .95), .05)
        self.assertGreater(lease_upper(unrestricted, 380, .95), .90)

    def test_an_unobserved_stratum_can_carry_its_entire_ordinary_mass(self):
        risk = episode_upper([.8, .2], [[1., 0.]], [1000], tail=.05)
        self.assertAlmostEqual(risk, .2 + .8 * (1 - .05 ** (1 / 1000)))

    def test_minimax_design_uses_challenges_only_with_supported_tail_restrictions(self):
        ordinary, stressed = [.994, .006], [.55, .45]
        limit = 1 - (1 - .05 / .95) ** (1 / 380)
        unrestricted = design(ordinary, [ordinary, stressed], limit, tail=.05)
        restricted = design(ordinary, [ordinary, stressed], limit, tail=.05, stratum_upper=[0., 1.])
        self.assertEqual(unrestricted.probabilities, (1., 0.))
        self.assertGreater(unrestricted.required_trials, 20000)
        self.assertEqual(restricted.probabilities, (0., 1.))
        self.assertLess(restricted.required_trials, 300)
        self.assertAlmostEqual(restricted.worst_case_test_risk, limit * .45 / .006)

    def test_optimal_protected_mix_must_cover_distinct_possible_hazard_strata(self):
        chosen = design([.8, .1, .1], [[.5, .5, 0.], [.5, 0., .5]], .02, tail=.05, stratum_upper=[0., 1., 1.])
        self.assertEqual(chosen.probabilities, (.5, .5))
        self.assertAlmostEqual(chosen.worst_case_test_risk, .05)
        blind = design([.8, .1, .1], [[.5, .5, 0.]], .02, tail=.05, stratum_upper=[0., 1., 1.])
        self.assertEqual(blind.worst_case_test_risk, 0.)
        self.assertIsNone(blind.required_trials)
