from math import log
import unittest

import numpy as np

from wide_transfer.decision_information import information_lower, release_information, symmetric_specialists
from wide_transfer.decision_separation import Alternatives, joint_separation


class DecisionInformationTests(unittest.TestCase):
    def test_dual_bound_meets_a_feasible_channel_at_the_three_world_optimum(self):
        harmful = np.c_[np.zeros(3), np.eye(3)]
        exposed = np.broadcast_to([0., 1., 1., 1.], harmful.shape)
        gain = exposed - 2 * harmful
        worlds = Alternatives(gain, harmful, exposed, np.ones(3))
        prior, risk, target = np.full(3, 1 / 3), .05, .80
        result = symmetric_specialists(1 / 3, 1., target, risk)
        active, error = result.release_probability, result.conditional_harm
        channel = np.where(harmful > 0, active * error, active * (1 - error) / 2)
        channel[:, 0] = 1 - active
        good, bad = log((1 - risk) / (2 / 3)), log(risk / (1 / 3))
        conditional = -(good + bad) / (1 - 2 * risk)
        coefficients = np.tile((good - conditional * risk, 0., conditional), (3, 1))
        bound = information_lower(worlds, target, risk, prior, prior @ channel, coefficients)
        self.assertAlmostEqual(bound, result.information)
        self.assertAlmostEqual(bound, release_information(prior, channel))
        self.assertAlmostEqual(bound, .21476197670247912)
        self.assertGreater(bound, 2 * joint_separation(worlds, target, risk) ** 2)
        self.assertLessEqual(information_lower(worlds, target, risk, prior, [1, 0, 0, 0], coefficients), bound)

    def test_tolerable_wrong_choices_can_require_no_information(self):
        result = symmetric_specialists(.025, 1., .80, .05)
        self.assertAlmostEqual(result.information, 0.)
        self.assertAlmostEqual(result.conditional_harm, .025)
        self.assertAlmostEqual(result.release_probability, .80 / .95)

    def test_expensive_wrong_choices_favor_informative_releases_with_abstention(self):
        result = symmetric_specialists(.99, 1., .80, .05)
        self.assertAlmostEqual(result.conditional_harm, .01)
        self.assertAlmostEqual(result.release_probability, .80 / .98)
        self.assertGreater(result.information, 3.5)
