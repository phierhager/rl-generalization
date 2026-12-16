import unittest

from wide_transfer.challenge_scope_bound import lower_effect


class ChallengeScopeBoundTest(unittest.TestCase):
    def test_global_assay_can_amplify_outside_the_candidate_support(self):
        common = lower_effect((.1, .9), ((.8, .2),), (.35,), ((0., 1.), (0., 1.)))
        self.assertAlmostEqual(common.lower, .04375)
        self.assertAlmostEqual(common.limiting_effects[0], .4375)
        self.assertEqual(common.limiting_effects[1], 0.)
        disjoint = lower_effect((0., 1.), ((.8, .2),), (.35,), ((0., 1.), (0., 1.)))
        self.assertEqual(disjoint.lower, 0.)

    def test_targeted_assay_checks_the_high_occupancy_context(self):
        result = lower_effect((.1, .9), ((.8, .2), (0., 1.)), (.35, .25), ((0., 1.), (0., 1.)))
        self.assertAlmostEqual(result.lower, .2625)
        self.assertAlmostEqual(result.limiting_effects[1], .25)

    def test_signed_effect_can_reverse_under_context_shift(self):
        result = lower_effect((.1, .9), ((.8, .2),), (.35,))
        self.assertAlmostEqual(result.lower, -.83125)
        self.assertEqual(result.limiting_effects[1], -1.)

    def test_joint_assays_can_reject_the_conditional_transport_hypothesis(self):
        with self.assertRaisesRegex(ValueError, 'contradict'):
            lower_effect((0., 1.), ((1., 0.),), (.6,), ((0., .1), (-1., 1.)))
        with self.assertRaisesRegex(ValueError, 'context weights'):
            lower_effect((.1, .9), ((1., .4),), (.6,))
